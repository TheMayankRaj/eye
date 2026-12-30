/**
 * Confidence-weighted binocular gaze fusion.
 *
 * Three personalised models are fitted at calibration: both eyes, left only,
 * right only. Each frame, every available model votes with weight
 *     w = eyeConfidence / cvError²
 * (inverse-variance weighting, scaled by how trustworthy its eyes look now).
 * Single-eye models only take part if calibration *validated* them as an
 * acceptable fallback. If neither eye is usable, no gaze is produced.
 */
import type { Point2 } from '../utils/gazeEstimator';
import type { FrameFeatures } from './eyeFeatureExtractor';
import { isAppearance, predictWithModel, type GazeModel } from './gazeRegression';

export interface FusionModels {
  both: GazeModel | null;
  left: GazeModel | null;
  right: GazeModel | null;
  /** Single-eye models allowed as fallback (validated at calibration). */
  leftValidated: boolean;
  rightValidated: boolean;
  /**
   * V5: when `both` is the appearance model (engine B), the best landmark model,
   * used on frames where engine B produced nothing (crop rejected, model busy).
   */
  bothFallback?: GazeModel | null;
}

export interface FusionResult {
  point: Point2 | null;
  /** Combined tracking confidence 0–1. */
  confidence: number;
  /** Which models contributed, e.g. "both+left". */
  used: string;
}

/** Minimum per-eye confidence for that eye to contribute at all. */
export const MIN_EYE_CONFIDENCE = 0.25;

/** Single-eye fallback is accepted if it is no worse than this × binocular error. */
export const FALLBACK_MAX_RATIO = 1.6;

export function isFallbackValid(single: GazeModel | null, both: GazeModel | null, maxDiagError = 0.12): boolean {
  if (!single) return false;
  if (single.cvError > maxDiagError) return false;
  return !both || single.cvError <= both.cvError * FALLBACK_MAX_RATIO;
}

export function fuseGaze(models: FusionModels, f: FrameFeatures, confLeft: number, confRight: number): FusionResult {
  const votes: Array<{ p: Point2; w: number; name: string; conf: number }> = [];
  const lOk = confLeft >= MIN_EYE_CONFIDENCE;
  const rOk = confRight >= MIN_EYE_CONFIDENCE;

  if (models.both && lOk && rOk) {
    let m = models.both;
    let p = predictWithModel(m, f);
    if (!p && models.bothFallback) {
      m = models.bothFallback;
      p = predictWithModel(m, f);
    }
    const conf = Math.min(confLeft, confRight);
    if (p) votes.push({ p, w: conf / m.cvError ** 2, name: isAppearance(m.kind) ? 'appearance' : 'both', conf });
  }
  if (models.left && models.leftValidated && lOk) {
    const p = predictWithModel(models.left, f);
    if (p) votes.push({ p, w: confLeft / models.left.cvError ** 2, name: 'left', conf: confLeft * 0.85 });
  }
  if (models.right && models.rightValidated && rOk) {
    const p = predictWithModel(models.right, f);
    if (p) votes.push({ p, w: confRight / models.right.cvError ** 2, name: 'right', conf: confRight * 0.85 });
  }
  if (votes.length === 0) return { point: null, confidence: 0, used: 'none' };

  const W = votes.reduce((s, v) => s + v.w, 0);
  const point = {
    x: votes.reduce((s, v) => s + v.p.x * v.w, 0) / W,
    y: votes.reduce((s, v) => s + v.p.y * v.w, 0) / W,
  };
  const confidence = Math.max(...votes.map((v) => v.conf));
  return { point, confidence, used: votes.map((v) => v.name).join('+') };
}
