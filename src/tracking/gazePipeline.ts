/**
 * GazePipeline — turns per-frame features into an on-screen gaze sample.
 *
 * V5 engine (default): the V4 chain without any clamping — off-screen gaze is
 * reported as 'off-screen' and never pulled onto the nearest edge key.
 *
 * V3/V4 engines:
 *   per-eye quality → natural-blink guard (hold / recover) → binocular fusion
 *   (geometric head-aware or V2 models) → quick correction → head-pose range
 *   check → outlier gate → adaptive filter (Kalman / One Euro / EMA)
 *   → fixation / saccade detection
 *
 * V2 engine: the same chain without the blink guard (V2 behaviour, for
 * side-by-side benchmarking on the same calibration).
 *
 * Legacy engine (V1): averaged-eye features → V1 polynomial model → EMA.
 *
 * Framework independent: any source of FrameFeatures can drive it.
 */
import { applyCorrection, poseOutOfRange, poseVector, type GazeCalibration } from '../calibration/calibrationEngine';
import { applyRegional } from '../calibration/keyboardCalibration';
import { predictGaze } from '../utils/calibration';
import type { Point2 } from '../utils/gazeEstimator';
import { isBlink } from '../utils/gazeEstimator';
import { clamp, GazeSmoother } from '../utils/smoothing';
import { fuseGaze } from './binocularFusion';
import { BlinkGuard, DEFAULT_BLINK_GUARD, type BlinkGuardConfig, type BlinkPhase, type LidSignal } from './blinkGuard';
import type { FrameFeatures } from './eyeFeatureExtractor';
import { DEFAULT_FIXATION, FixationDetector, type FixationConfig, type FixationState } from './fixationDetector';
import type { HeadPose } from './headPoseEstimator';
import { AdaptiveKalman2D, DEFAULT_KALMAN, type KalmanParams } from './kalmanFilter';
import { DEFAULT_ONE_EURO, OneEuroFilter2D, OutlierGate, type OneEuroParams } from './oneEuroFilter';
import { eyeQuality, RunningMedian, type EyeQuality } from './trackingConfidence';

export type Engine = 'v5' | 'v4' | 'v3' | 'v2' | 'legacy';
export type FilterKind = 'kalman' | 'one-euro' | 'ema';
export type GazeStatus = 'no-face' | 'no-eyes' | 'blink' | 'eyes-closed' | 'uncalibrated' | 'low-confidence' | 'out-of-range' | 'off-screen' | 'ok';

export interface PipelineConfig {
  engine: Engine;
  filter: FilterKind;
  oneEuro: OneEuroParams;
  kalman: KalmanParams;
  /** Legacy EMA smoothing amount (0–0.95). */
  emaSmoothing: number;
  fixation: FixationConfig;
  /** Below this combined confidence, selection is blocked. */
  minConfidence: number;
  blink: BlinkGuardConfig;
}

export const DEFAULT_PIPELINE: PipelineConfig = {
  engine: 'v5',
  filter: 'kalman',
  oneEuro: DEFAULT_ONE_EURO,
  kalman: DEFAULT_KALMAN,
  emaSmoothing: 0.7,
  fixation: DEFAULT_FIXATION,
  minConfidence: 0.45,
  blink: DEFAULT_BLINK_GUARD,
};

export interface GazeSample {
  t: number;
  /** Camera capture time of the frame, if the browser reports it (else = t). */
  captureT: number;
  status: GazeStatus;
  /** Gaze in CSS px before temporal filtering (after quick correction). */
  raw: Point2 | null;
  /** Filtered gaze in CSS px (drives the cursor and selection). */
  point: Point2 | null;
  /** Model output in normalised units, without quick correction (for corrections / benchmarks). */
  modelPoint: Point2 | null;
  confidence: number;
  eyes: { left: EyeQuality | null; right: EyeQuality | null };
  used: string;
  pose: HeadPose | null;
  fixation: FixationState;
  /** Name of the head-pose dimension outside the calibrated range, if any. */
  outOfRange: string | null;
  /** Natural-blink guard phase (V3). */
  blink: BlinkPhase;
  /** Lowest eye-openness ratio relative to the user's baseline, if known. */
  lidRatio: number | null;
}

export interface PipelineInput {
  t: number;
  captureT?: number;
  faceDetected: boolean;
  features: FrameFeatures | null;
}

export interface Viewport {
  width: number;
  height: number;
}

/** True if p lies inside the viewport (CSS px). Off-screen gaze is never moved onto the screen. */
export function onScreen(p: Point2, vp: Viewport): boolean {
  return p.x >= 0 && p.y >= 0 && p.x <= vp.width && p.y <= vp.height;
}

/** Out-of-range must persist this long before selection is paused. */
export const OUT_OF_RANGE_HOLD_MS = 800;

const LOST: FixationState = { state: 'lost', durationMs: 0, dispersionPx: 0, velocityPx: 0, centroid: null, recent: [] };

/**
 * Lid signal for the blink guard. Natural blinks close both eyes together, so
 * the signal follows the MORE open eye (highest openness ratio, lowest blink
 * score): a wink, a droopy lid or one occluded eye is not a blink, and the
 * other eye keeps tracking.
 */
export function lidSignal(f: FrameFeatures, ql: EyeQuality, qr: EyeQuality): LidSignal {
  const ratios = [f.left ? ql.openRatio : null, f.right ? qr.openRatio : null].filter((r): r is number => r !== null);
  const scores = [f.left ? f.blink?.left : undefined, f.right ? f.blink?.right : undefined].filter((s): s is number => typeof s === 'number' && Number.isFinite(s));
  return { ratio: ratios.length ? Math.max(...ratios) : null, score: scores.length ? Math.min(...scores) : NaN };
}

export class GazePipeline {
  calibration: GazeCalibration | null = null;
  config: PipelineConfig;
  private oneEuro: OneEuroFilter2D;
  private kalman: AdaptiveKalman2D;
  private ema: GazeSmoother;
  private gate = new OutlierGate(200);
  private fixation: FixationDetector;
  private blinkGuard: BlinkGuard;
  private lastPoint: Point2 | null = null;
  private openL = new RunningMedian(120);
  private openR = new RunningMedian(120);
  private outSince: number | null = null;

  constructor(config: Partial<PipelineConfig> = {}) {
    this.config = { ...DEFAULT_PIPELINE, ...config };
    this.oneEuro = new OneEuroFilter2D(this.config.oneEuro);
    this.kalman = new AdaptiveKalman2D(this.kalmanParams());
    this.ema = new GazeSmoother({ smoothing: this.config.emaSmoothing });
    this.fixation = new FixationDetector(this.config.fixation);
    this.blinkGuard = new BlinkGuard(this.config.blink);
  }

  /** V3 is kept as the unchanged baseline: no in-saccade velocity damping (added in V4). */
  private kalmanParams(): KalmanParams {
    return this.config.engine === 'v3' ? { ...this.config.kalman, saccadeVelocityKeep: 1 } : this.config.kalman;
  }

  setConfig(config: Partial<PipelineConfig>) {
    const engineChanged = config.engine && config.engine !== this.config.engine;
    const filterChanged = config.filter && config.filter !== this.config.filter;
    this.config = { ...this.config, ...config };
    this.oneEuro.setParams(this.config.oneEuro);
    this.kalman.setParams(this.kalmanParams());
    this.ema.setSmoothing(this.config.emaSmoothing);
    this.fixation.config = this.config.fixation;
    this.blinkGuard.config = { ...this.config.blink };
    if (engineChanged || filterChanged) this.resetFilters();
  }

  setCalibration(cal: GazeCalibration | null) {
    this.calibration = cal;
    this.resetFilters();
    this.outSince = null;
  }

  /** Apply a quick correction (normalised offset and optional scale about the centre). */
  setCorrection(offset: Point2, scale: Point2 = { x: 1, y: 1 }) {
    if (this.calibration) this.calibration = { ...this.calibration, offset, scale };
  }

  /** Blink statistics since start (for diagnostics and the benchmark). */
  get blinkStats() {
    return { ...this.blinkGuard.stats };
  }

  /** Current measurement-noise estimate of the Kalman filter (px). */
  get noiseEstimatePx() {
    return this.kalman.noisePx;
  }

  private resetFilters() {
    this.oneEuro.reset();
    this.kalman.reset();
    this.ema.reset();
    this.gate.reset();
    this.fixation.reset();
    this.blinkGuard.reset();
    this.lastPoint = null;
  }

  private filterPoint(p: Point2, t: number, vp: Viewport): Point2 {
    switch (this.config.filter) {
      case 'kalman':
        return this.kalman.filter(p, t);
      case 'one-euro':
        return this.oneEuro.filter(p, t);
      default:
        return this.emaPx(p, vp);
    }
  }

  /** Restart the filters at a known point (after a blink) so they neither lag nor jump. */
  private seedFilters(p: Point2, t: number) {
    this.oneEuro.reset();
    this.kalman.reset();
    this.gate.reset();
    this.oneEuro.filter(p, t - 1);
    this.kalman.filter(p, t - 1);
    this.lastPoint = p;
  }

  process(input: PipelineInput, vp: Viewport): GazeSample {
    const { t } = input;
    const f = input.features;
    this.fixation.setViewport(vp.width, vp.height);
    this.gate.jumpThreshold = Math.hypot(vp.width, vp.height) * 0.22;

    const base = (status: GazeStatus, extra: Partial<GazeSample> = {}): GazeSample => ({
      t,
      captureT: input.captureT ?? t,
      status,
      raw: null,
      point: null,
      modelPoint: null,
      confidence: 0,
      eyes: { left: null, right: null },
      used: 'none',
      pose: f?.pose ?? null,
      fixation: LOST,
      outOfRange: null,
      blink: 'open',
      lidRatio: null,
      ...extra,
    });

    if (!input.faceDetected || !f) {
      this.resetFilters();
      this.outSince = null;
      return base('no-face');
    }

    const cal = this.calibration;
    const bl = cal?.baselines.left ?? this.openL.get();
    const br = cal?.baselines.right ?? this.openR.get();
    const ql = eyeQuality(f.left, bl, f.blink?.left ?? NaN);
    const qr = eyeQuality(f.right, br, f.blink?.right ?? NaN);
    if (f.left && !ql.closed && ql.confidence > 0.5) this.openL.push(f.left.openness);
    if (f.right && !qr.closed && qr.confidence > 0.5) this.openR.push(f.right.openness);
    const eyes = { left: ql, right: qr };
    const lid = lidSignal(f, ql, qr);

    if (this.config.engine === 'legacy') return this.processLegacy(input, vp, eyes);

    let reopenedAt: Point2 | null = null;
    if (this.blinkGuarded) {
      // ---- Natural blink guard: hold the pre-blink point, never act on closing frames.
      const g = this.blinkGuard.update(t, lid);
      if (g.phase !== 'open') {
        const hold = g.holdPoint ?? this.lastPoint;
        return base(g.phase === 'blink' ? 'blink' : 'eyes-closed', {
          eyes,
          point: hold,
          blink: g.phase,
          lidRatio: lid.ratio,
          fixation: this.fixation.update(hold, t, 'blink'),
        });
      }
      if (g.reopened && g.holdPoint) reopenedAt = g.holdPoint;
    } else {
      const blink = (ql.closed && qr.closed) || (ql.closed && !f.right) || (qr.closed && !f.left);
      if (blink) return base('blink', { eyes, point: this.lastPoint, lidRatio: lid.ratio, fixation: this.fixation.update(this.lastPoint, t, 'blink') });
    }

    if (!f.left && !f.right) return base('no-eyes', { eyes, point: this.lastPoint });
    if (!cal) return base('uncalibrated', { eyes, confidence: Math.max(ql.confidence, qr.confidence), lidRatio: lid.ratio });

    const fused = fuseGaze(cal.models, f, ql.confidence, qr.confidence);
    if (!fused.point) {
      return base('low-confidence', { eyes, point: this.lastPoint, lidRatio: lid.ratio, fixation: this.fixation.update(this.lastPoint, t, 'blink') });
    }

    // The V4 regional correction is part of the model; the quick correction (offset/scale) stays outermost.
    const modelPoint = applyRegional(cal.regional, fused.point);
    const c = applyCorrection(cal, modelPoint);
    // V5: predictions are NEVER clamped. A gaze below the screen must not become a
    // point on the bottom key row — it is reported as 'off-screen' and selects nothing.
    // (V4 and older clamp, unchanged, so they stay comparable.)
    const unclamped = this.config.engine === 'v5';
    const norm = unclamped ? c : { x: clamp(c.x, -0.03, 1.03), y: clamp(c.y, -0.03, 1.03) };
    const raw = { x: norm.x * vp.width, y: norm.y * vp.height };

    const out = poseOutOfRange(cal, f);
    if (out) this.outSince ??= t;
    else this.outSince = null;
    const outOfRange = out && this.outSince !== null && t - this.outSince >= OUT_OF_RANGE_HOLD_MS ? out : null;

    if (reopenedAt) this.seedFilters(reopenedAt, t);

    const gated = this.gate.push(raw, t);
    let point = this.lastPoint;
    if (gated) {
      const filtered = this.filterPoint(gated, t, vp);
      point = unclamped ? filtered : { x: clamp(filtered.x, 0, vp.width), y: clamp(filtered.y, 0, vp.height) };
      this.lastPoint = point;
    }
    const fixation = this.fixation.update(point, t, 'ok');
    if (this.blinkGuarded) this.blinkGuard.record(t, point, lid.ratio);

    let status: GazeStatus = 'ok';
    if (outOfRange) status = 'out-of-range';
    else if (unclamped && point && !onScreen(point, vp)) status = 'off-screen';
    else if (fused.confidence < this.config.minConfidence) status = 'low-confidence';

    return {
      t,
      captureT: input.captureT ?? t,
      status,
      raw,
      point,
      modelPoint,
      confidence: fused.confidence,
      eyes,
      used: fused.used,
      pose: f.pose,
      fixation,
      outOfRange,
      blink: 'open',
      lidRatio: lid.ratio,
    };
  }

  /** V3 and later hold the pre-blink point through natural blinks. */
  private get blinkGuarded() {
    const e = this.config.engine;
    return e === 'v3' || e === 'v4' || e === 'v5';
  }

  private emaPx(p: Point2, vp: Viewport): Point2 {
    const s = this.ema.next({ x: p.x / vp.width, y: p.y / vp.height });
    return { x: s.x * vp.width, y: s.y * vp.height };
  }

  /** The original V1 behaviour, unchanged, for side-by-side benchmarking. */
  private processLegacy(input: PipelineInput, vp: Viewport, eyes: GazeSample['eyes']): GazeSample {
    const { t } = input;
    const f = input.features!;
    const lf = f.legacy;
    const cal = this.calibration;
    const common = {
      t,
      captureT: input.captureT ?? t,
      eyes,
      used: 'legacy',
      pose: f.pose,
      outOfRange: null,
      modelPoint: null as Point2 | null,
      blink: 'open' as BlinkPhase,
      lidRatio: null,
    };
    if (!lf) return { ...common, status: 'no-eyes', raw: null, point: this.lastPoint, confidence: 0, fixation: LOST };
    if (isBlink(lf.openness, cal?.legacy?.baselineOpenness)) {
      return { ...common, status: 'blink', raw: null, point: this.lastPoint, confidence: 0, fixation: this.fixation.update(this.lastPoint, t, 'blink') };
    }
    if (!cal?.legacy) return { ...common, status: 'uncalibrated', raw: null, point: null, confidence: 1, fixation: LOST };
    const p = predictGaze(cal.legacy, lf);
    const bounded = { x: clamp(p.x, -0.05, 1.05), y: clamp(p.y, -0.05, 1.05) };
    const s = this.ema.next(bounded);
    const point = { x: clamp(s.x, 0, 1) * vp.width, y: clamp(s.y, 0, 1) * vp.height };
    this.lastPoint = point;
    return {
      ...common,
      status: 'ok',
      raw: { x: bounded.x * vp.width, y: bounded.y * vp.height },
      point,
      modelPoint: p,
      confidence: 1,
      fixation: this.fixation.update(point, t, 'ok'),
    };
  }
}

/**
 * Posture monitor: compares the recent median head pose with the pose during
 * calibration and reports whether the user has moved enough that a quick
 * correction is likely to help (moved) — independent of the hard out-of-range
 * pause handled by the pipeline.
 */
export interface PostureChange {
  moved: boolean;
  /** Largest relative change as a fraction of its threshold (≥ 1 means moved). */
  severity: number;
  /** What changed most: 'distance' | 'position' | 'rotation'. */
  kind: 'distance' | 'position' | 'rotation' | null;
  delta: { yawDeg: number; pitchDeg: number; txCm: number; tyCm: number; tzCm: number };
}

/** Thresholds (deg, deg, cm, cm, cm) beyond which the posture counts as changed. */
export const POSTURE_THRESHOLDS = { yawDeg: 7, pitchDeg: 6, txCm: 3.5, tyCm: 3, tzCm: 6 };

export class PostureMonitor {
  private buf: Array<{ t: number; v: number[] }> = [];
  constructor(
    public windowMs = 2000,
    public holdMs = 1500,
  ) {}
  private since: number | null = null;

  reset() {
    this.buf = [];
    this.since = null;
  }

  update(t: number, f: FrameFeatures | null, cal: GazeCalibration | null): PostureChange | null {
    if (!f || !cal || f.pose.source !== cal.poseSource || !cal.poseRef) return null;
    this.buf.push({ t, v: poseVector(f) });
    while (this.buf.length && t - this.buf[0].t > this.windowMs) this.buf.shift();
    if (this.buf.length < 10) return null;
    const med = (i: number) => {
      const s = this.buf.map((b) => b.v[i]).sort((a, b) => a - b);
      return s[s.length >> 1];
    };
    const d = [0, 1, 2, 3, 4, 5].map((i) => med(i) - cal.poseRef[i]);
    const delta = { yawDeg: (d[0] * 180) / Math.PI, pitchDeg: (d[1] * 180) / Math.PI, txCm: d[3], tyCm: d[4], tzCm: d[5] };
    const T = POSTURE_THRESHOLDS;
    const parts: Array<[PostureChange['kind'], number]> = [
      ['rotation', Math.max(Math.abs(delta.yawDeg) / T.yawDeg, Math.abs(delta.pitchDeg) / T.pitchDeg)],
      ['position', Math.max(Math.abs(delta.txCm) / T.txCm, Math.abs(delta.tyCm) / T.tyCm)],
      ['distance', Math.abs(delta.tzCm) / T.tzCm],
    ];
    parts.sort((a, b) => b[1] - a[1]);
    const severity = parts[0][1];
    if (severity >= 1) this.since ??= t;
    else this.since = null;
    const moved = this.since !== null && t - this.since >= this.holdMs;
    return { moved, severity, kind: severity >= 1 ? parts[0][0] : null, delta };
  }
}
