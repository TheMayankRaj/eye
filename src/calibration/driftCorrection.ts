/**
 * Safe drift correction: the user looks at ONE known reference target and the
 * median prediction error becomes a small additive offset.
 *
 * The model itself is never retrained here, and keyboard selections are never
 * used as assumed ground truth. Large or unstable offsets are rejected and a
 * full recalibration is suggested instead.
 */
import type { Point2 } from '../utils/gazeEstimator';
import { median } from '../utils/smoothing';

export interface DriftEstimate {
  accepted: boolean;
  /** New absolute offset (normalised units) to add to model predictions. */
  offset: Point2;
  /** Offset size as a fraction of the screen diagonal. */
  magnitude: number;
  /** RMS scatter of predictions (fraction of diagonal) — fixation stability. */
  dispersion: number;
  reason: string;
}

export const MAX_DRIFT_OFFSET = 0.15;
export const MAX_DRIFT_DISPERSION = 0.06;
export const MIN_DRIFT_SAMPLES = 15;

/**
 * @param predictions model predictions WITHOUT any existing offset (normalised)
 * @param target reference target (normalised)
 * @param aspect viewport width / height
 */
export function estimateDriftOffset(predictions: Point2[], target: Point2, aspect: number): DriftEstimate {
  const wx = aspect / Math.hypot(aspect, 1);
  const wy = 1 / Math.hypot(aspect, 1);
  if (predictions.length < MIN_DRIFT_SAMPLES) {
    return { accepted: false, offset: { x: 0, y: 0 }, magnitude: 0, dispersion: 0, reason: 'Not enough valid gaze samples — keep your eyes on the dot.' };
  }
  const mx = median(predictions.map((p) => p.x));
  const my = median(predictions.map((p) => p.y));
  const dispersion = Math.sqrt(
    predictions.reduce((s, p) => s + ((p.x - mx) * wx) ** 2 + ((p.y - my) * wy) ** 2, 0) / predictions.length,
  );
  const offset = { x: target.x - mx, y: target.y - my };
  const magnitude = Math.hypot(offset.x * wx, offset.y * wy);
  if (dispersion > MAX_DRIFT_DISPERSION) {
    return { accepted: false, offset, magnitude, dispersion, reason: 'Gaze was too unsteady to measure drift reliably.' };
  }
  if (magnitude > MAX_DRIFT_OFFSET) {
    return { accepted: false, offset, magnitude, dispersion, reason: 'The drift is too large for a simple correction — please run a full calibration.' };
  }
  return { accepted: true, offset, magnitude, dispersion, reason: 'Offset updated.' };
}
