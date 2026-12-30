/**
 * Gaze calibration: maps eye features to normalised screen coordinates.
 *
 * Model: two independent ridge-regularised regressions (one for x, one for y)
 * over a small second-order polynomial of standardised features:
 *
 *   φ(f) = [1, h, v, open, yaw, pitch, h², v², h·v]
 *
 * Head yaw/pitch terms give partial compensation for moderate head movement;
 * eye openness helps vertical estimation because the eyelids follow the eyes.
 */
import type { GazeFeatures, Point2 } from './gazeEstimator';
import { median } from './smoothing';

export interface CalibrationSample {
  features: GazeFeatures;
  /** Target position in normalised viewport coordinates (0–1). */
  target: Point2;
}

export interface Viewport {
  width: number;
  height: number;
}

export interface CalibrationModel {
  mean: number[];
  std: number[];
  wx: number[];
  wy: number[];
  /** Median eye openness while looking at targets (used for blink detection). */
  baselineOpenness: number;
  reference: {
    faceCenter: Point2;
    faceScale: number;
    viewport: Viewport;
  };
  sampleCount: number;
  createdAt: number;
}

/** Nine calibration targets, normalised to the viewport, shown in this order. */
export const CALIBRATION_POINTS: Array<Point2 & { label: string }> = [
  { x: 0.08, y: 0.1, label: 'Top left' },
  { x: 0.5, y: 0.1, label: 'Top centre' },
  { x: 0.92, y: 0.1, label: 'Top right' },
  { x: 0.08, y: 0.5, label: 'Middle left' },
  { x: 0.5, y: 0.5, label: 'Centre' },
  { x: 0.92, y: 0.5, label: 'Middle right' },
  { x: 0.08, y: 0.9, label: 'Bottom left' },
  { x: 0.5, y: 0.9, label: 'Bottom centre' },
  { x: 0.92, y: 0.9, label: 'Bottom right' },
];

/** Extra targets (not used for fitting) to measure real accuracy. */
export const VALIDATION_POINTS: Point2[] = [
  { x: 0.3, y: 0.3 },
  { x: 0.7, y: 0.3 },
  { x: 0.7, y: 0.7 },
  { x: 0.3, y: 0.7 },
];

const RAW_DIM = 5;
const STD_FLOOR = [0.004, 0.004, 0.006, 0.01, 0.01];

export function rawVector(f: GazeFeatures): number[] {
  return [f.h, f.v, f.openness, f.yaw, f.pitch];
}

export function expand(z: number[]): number[] {
  const [h, v, o, yaw, pitch] = z;
  return [1, h, v, o, yaw, pitch, h * h, v * v, h * v];
}

/** Solve A·x = b with Gaussian elimination and partial pivoting. */
export function solveLinearSystem(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    }
    if (Math.abs(M[pivot][col]) < 1e-12) throw new Error('Calibration matrix is singular');
    [M[col], M[pivot]] = [M[pivot], M[col]];
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col] / M[col][col];
      if (factor === 0) continue;
      for (let c = col; c <= n; c++) M[r][c] -= factor * M[col][c];
    }
  }
  return M.map((row, i) => row[n] / row[i]);
}

/** Ridge regression (intercept not penalised). Returns weights for X·w ≈ y. */
export function ridgeRegression(X: number[][], y: number[], lambda: number): number[] {
  const d = X[0].length;
  const XtX = Array.from({ length: d }, () => new Array<number>(d).fill(0));
  const Xty = new Array<number>(d).fill(0);
  for (let i = 0; i < X.length; i++) {
    const row = X[i];
    for (let a = 0; a < d; a++) {
      Xty[a] += row[a] * y[i];
      for (let b = a; b < d; b++) XtX[a][b] += row[a] * row[b];
    }
  }
  for (let a = 0; a < d; a++) {
    for (let b = 0; b < a; b++) XtX[a][b] = XtX[b][a];
    if (a > 0) XtX[a][a] += lambda;
  }
  return solveLinearSystem(XtX, Xty);
}

const dot = (a: number[], b: number[]) => a.reduce((s, v, i) => s + v * b[i], 0);

function standardize(raw: number[], mean: number[], std: number[]): number[] {
  return raw.map((v, i) => (v - mean[i]) / std[i]);
}

export interface FitOptions {
  lambda?: number;
  viewport?: Viewport;
  now?: number;
}

export function fitCalibration(samples: CalibrationSample[], opts: FitOptions = {}): CalibrationModel {
  const distinctTargets = new Set(samples.map((s) => `${s.target.x.toFixed(3)},${s.target.y.toFixed(3)}`));
  if (samples.length < 20 || distinctTargets.size < 5) {
    throw new Error('Not enough valid calibration samples');
  }
  const raws = samples.map((s) => rawVector(s.features));
  const mean = new Array<number>(RAW_DIM).fill(0);
  for (const r of raws) r.forEach((v, i) => (mean[i] += v / raws.length));
  const std = mean.map((m, i) => {
    const variance = raws.reduce((s, r) => s + (r[i] - m) ** 2, 0) / raws.length;
    return Math.max(Math.sqrt(variance), STD_FLOOR[i]);
  });

  const X = raws.map((r) => expand(standardize(r, mean, std)));
  const lambda = opts.lambda ?? 1;
  const wx = ridgeRegression(
    X,
    samples.map((s) => s.target.x),
    lambda,
  );
  const wy = ridgeRegression(
    X,
    samples.map((s) => s.target.y),
    lambda,
  );

  const centers = samples.map((s) => s.features.faceCenter);
  return {
    mean,
    std,
    wx,
    wy,
    baselineOpenness: median(samples.map((s) => s.features.openness)),
    reference: {
      faceCenter: { x: median(centers.map((c) => c.x)), y: median(centers.map((c) => c.y)) },
      faceScale: median(samples.map((s) => s.features.faceScale)),
      viewport: opts.viewport ?? { width: 0, height: 0 },
    },
    sampleCount: samples.length,
    createdAt: opts.now ?? Date.now(),
  };
}

/** Predict a normalised screen position (may fall slightly outside 0–1). */
export function predictGaze(model: CalibrationModel, f: GazeFeatures): Point2 {
  const phi = expand(standardize(rawVector(f), model.mean, model.std));
  return { x: dot(phi, model.wx), y: dot(phi, model.wy) };
}

/**
 * Reject unstable samples collected for a single target: drops samples whose
 * iris features deviate from the median by more than 3 robust standard
 * deviations (MAD-based), which removes saccades, partial blinks and
 * landmark glitches.
 */
export function filterStableSamples(features: GazeFeatures[]): GazeFeatures[] {
  if (features.length < 3) return features;
  const keys: Array<'h' | 'v'> = ['h', 'v'];
  const stats = keys.map((k) => {
    const vals = features.map((f) => f[k]);
    const med = median(vals);
    const mad = median(vals.map((v) => Math.abs(v - med)));
    return { k, med, limit: Math.max(3 * 1.4826 * mad, 0.004) };
  });
  return features.filter((f) => stats.every((s) => Math.abs(f[s.k] - s.med) <= s.limit));
}

/** Spread of iris features at one target — large values mean the gaze was unstable. */
export function sampleSpread(features: GazeFeatures[]): number {
  if (features.length < 2) return Infinity;
  const hs = features.map((f) => f.h);
  const vs = features.map((f) => f.v);
  const mh = median(hs);
  const mv = median(vs);
  return Math.max(median(hs.map((v) => Math.abs(v - mh))), median(vs.map((v) => Math.abs(v - mv))));
}

export type CalibrationQuality = 'excellent' | 'good' | 'fair' | 'poor';

export interface ValidationPoint {
  target: Point2;
  predicted: Point2;
  errorPx: number;
}

export interface ValidationReport {
  points: ValidationPoint[];
  meanErrorPx: number;
  maxErrorPx: number;
  /** Mean error as a percentage of the viewport diagonal. */
  meanErrorPct: number;
  quality: CalibrationQuality;
}

/**
 * Typical webcam gaze estimation reaches a few degrees of visual angle, which
 * is several percent of a laptop screen — these thresholds reflect that.
 */
export function gradeQuality(errorPct: number): CalibrationQuality {
  if (errorPct < 6) return 'excellent';
  if (errorPct < 10) return 'good';
  if (errorPct < 15) return 'fair';
  return 'poor';
}

export function evaluateValidation(
  pairs: Array<{ target: Point2; predicted: Point2 }>,
  viewport: Viewport,
): ValidationReport {
  const diag = Math.hypot(viewport.width, viewport.height) || 1;
  const points = pairs.map(({ target, predicted }) => ({
    target,
    predicted,
    errorPx: Math.hypot((predicted.x - target.x) * viewport.width, (predicted.y - target.y) * viewport.height),
  }));
  const meanErrorPx = points.reduce((s, p) => s + p.errorPx, 0) / Math.max(points.length, 1);
  const maxErrorPx = points.reduce((m, p) => Math.max(m, p.errorPx), 0);
  const meanErrorPct = (meanErrorPx / diag) * 100;
  return { points, meanErrorPx, maxErrorPx, meanErrorPct, quality: gradeQuality(meanErrorPct) };
}

export const QUALITY_GUIDANCE: Record<CalibrationQuality, string> = {
  excellent: 'Tracking looks strong. Keep your head in roughly the same position while typing.',
  good: 'Good enough for comfortable typing with the default key size.',
  fair: 'Usable, but consider a larger keyboard size or longer dwell time in Settings. Better lighting and keeping your head still usually help.',
  poor: 'Accuracy is low. Improve lighting on your face, centre yourself 40–60 cm from the camera, keep your head still, and recalibrate.',
};

export type DriftReason = 'distance' | 'position' | 'screen';

export const DRIFT_TEXT: Record<DriftReason, string> = {
  distance: 'You moved noticeably closer to or further from the camera.',
  position: 'Your head position changed significantly since calibration.',
  screen: 'The window size changed significantly since calibration.',
};

/** Has the screen changed enough that the calibration mapping is no longer valid? */
export function viewportChanged(ref: Viewport, now: Viewport, tolerance = 0.12): boolean {
  if (!ref.width || !ref.height) return false;
  return (
    Math.abs(now.width - ref.width) / ref.width > tolerance || Math.abs(now.height - ref.height) / ref.height > tolerance
  );
}

/** Has the user moved enough relative to the camera to break the calibration? */
export function userMoved(model: CalibrationModel, f: GazeFeatures): DriftReason | null {
  const ref = model.reference;
  const scaleRatio = f.faceScale / ref.faceScale;
  if (scaleRatio < 0.78 || scaleRatio > 1.28) return 'distance';
  const shift = Math.hypot(f.faceCenter.x - ref.faceCenter.x, f.faceCenter.y - ref.faceCenter.y);
  if (shift > 0.16) return 'position';
  return null;
}
