/**
 * Instant calibration recovery (≈ 1–3 s).
 *
 * 1-point: the user looks at the centre dot; the median model error becomes a
 *          small additive offset (fixes small positional drift).
 * 3-point: if the 1-point offset is large, or the user moved closer/further,
 *          two more dots are shown and an offset + per-axis scale (about the
 *          screen centre) is fitted, regularised toward "no scale change".
 *
 * The gaze model itself is never retrained here, keyboard selections are
 * never used as assumed ground truth, and corrections that are too large or
 * too unstable are rejected with a recommendation to recalibrate fully.
 */
import type { Point2 } from '../utils/gazeEstimator';
import { median } from '../utils/smoothing';

export interface CorrectionRecord {
  target: Point2;
  /** Model predictions WITHOUT any correction (normalised). */
  predictions: Point2[];
}

export interface Correction {
  offset: Point2;
  scale: Point2;
}

export interface CorrectionResult extends Correction {
  accepted: boolean;
  /** Change of the corrected position at the screen centre, as a fraction of the diagonal. */
  magnitude: number;
  /** RMS scatter of predictions around their median (fraction of diagonal). */
  dispersion: number;
  /** Error before correction at the measured dots (px, mean) — how far off the existing calibration was. */
  errorBeforePx: number;
  /** Residual error after correction at the measured dots (px, mean). */
  errorAfterPx: number;
  points: number;
  reason: string;
  recommendFull: boolean;
}

export const CORRECTION_POINTS: Point2[] = [
  { x: 0.5, y: 0.5 },
  { x: 0.18, y: 0.22 },
  { x: 0.82, y: 0.78 },
];

export const MAX_OFFSET = 0.15;
export const MAX_DISPERSION = 0.06;
export const MIN_SAMPLES = 12;
/** A 1-point offset larger than this (fraction of diagonal) asks for the 3-point correction. */
export const ONE_POINT_LIMIT = 0.04;
export const SCALE_RANGE: [number, number] = [0.8, 1.25];

const apply = (c: Correction, p: Point2): Point2 => ({ x: 0.5 + c.scale.x * (p.x - 0.5) + c.offset.x, y: 0.5 + c.scale.y * (p.y - 0.5) + c.offset.y });

export function estimateCorrection(records: CorrectionRecord[], vp: { width: number; height: number }, previous: Correction): CorrectionResult {
  const diag = Math.hypot(vp.width, vp.height) || 1;
  const wx = vp.width / diag;
  const wy = vp.height / diag;
  const usable = records.filter((r) => r.predictions.length >= MIN_SAMPLES);
  const base: CorrectionResult = {
    accepted: false,
    offset: previous.offset,
    scale: previous.scale,
    magnitude: 0,
    dispersion: 0,
    errorBeforePx: 0,
    errorAfterPx: 0,
    points: usable.length,
    reason: '',
    recommendFull: false,
  };
  if (!usable.length) return { ...base, reason: 'Not enough valid gaze samples — keep your eyes on the dot.' };

  const meds = usable.map((r) => ({ t: r.target, p: { x: median(r.predictions.map((q) => q.x)), y: median(r.predictions.map((q) => q.y)) }, preds: r.predictions }));
  const dispersion = Math.sqrt(
    meds.reduce((s, m) => s + m.preds.reduce((a, q) => a + ((q.x - m.p.x) * wx) ** 2 + ((q.y - m.p.y) * wy) ** 2, 0) / m.preds.length, 0) / meds.length,
  );
  const errPx = (c: Correction) => meds.reduce((s, m) => s + Math.hypot((apply(c, m.p).x - m.t.x) * vp.width, (apply(c, m.p).y - m.t.y) * vp.height), 0) / meds.length;
  const errorBeforePx = errPx(previous);
  if (dispersion > MAX_DISPERSION) return { ...base, dispersion, errorBeforePx, reason: 'Gaze was too unsteady to measure the correction reliably.' };

  let next: Correction;
  if (meds.length < 3) {
    // Offset only, keeping the previous scale.
    const m = meds[0];
    next = {
      scale: previous.scale,
      offset: { x: m.t.x - (0.5 + previous.scale.x * (m.p.x - 0.5)), y: m.t.y - (0.5 + previous.scale.y * (m.p.y - 0.5)) },
    };
  } else {
    // Per axis: t − 0.5 = s·(p − 0.5) + o, ridge-regularised toward s = 1.
    const fitAxis = (k: 'x' | 'y') => {
      const lambda = 0.02;
      const u = meds.map((m) => m.p[k] - 0.5);
      const y = meds.map((m) => m.t[k] - 0.5);
      const n = u.length;
      const su = u.reduce((a, b) => a + b, 0);
      const suu = u.reduce((a, b) => a + b * b, 0);
      const sy = y.reduce((a, b) => a + b, 0);
      const suy = u.reduce((a, b, i) => a + b * y[i], 0);
      // Minimise Σ(y − s·u − o)² + λ(s − 1)²
      const a11 = suu + lambda;
      const a12 = su;
      const a22 = n;
      const b1 = suy + lambda;
      const b2 = sy;
      const det = a11 * a22 - a12 * a12;
      const s = (b1 * a22 - a12 * b2) / det;
      const o = (a11 * b2 - a12 * b1) / det;
      return { s, o };
    };
    const fx = fitAxis('x');
    const fy = fitAxis('y');
    next = { scale: { x: fx.s, y: fy.s }, offset: { x: fx.o, y: fy.o } };
  }

  const centreBefore = apply(previous, { x: 0.5, y: 0.5 });
  const centreAfter = apply(next, { x: 0.5, y: 0.5 });
  const magnitude = Math.hypot((centreAfter.x - centreBefore.x) * wx, (centreAfter.y - centreBefore.y) * wy);
  const offsetSize = Math.hypot(next.offset.x * wx, next.offset.y * wy);
  const errorAfterPx = errPx(next);
  const out = { ...base, ...next, magnitude, dispersion, errorBeforePx, errorAfterPx };

  const scaleOk = next.scale.x >= SCALE_RANGE[0] && next.scale.x <= SCALE_RANGE[1] && next.scale.y >= SCALE_RANGE[0] && next.scale.y <= SCALE_RANGE[1];
  if (offsetSize > MAX_OFFSET || !scaleOk) {
    return { ...out, offset: previous.offset, scale: previous.scale, reason: 'The change is too large for a quick correction — a full calibration is recommended.', recommendFull: true };
  }
  return { ...out, accepted: true, reason: meds.length >= 3 ? 'Offset and scale updated.' : 'Offset updated.' };
}

/** After the centre dot: is a 3-point correction warranted? */
export function wantsThreePoints(oneResult: CorrectionResult, postureKind: 'distance' | 'position' | 'rotation' | null): boolean {
  if (!oneResult.accepted && !oneResult.recommendFull) return false;
  return oneResult.recommendFull || oneResult.magnitude > ONE_POINT_LIMIT || postureKind === 'distance';
}
