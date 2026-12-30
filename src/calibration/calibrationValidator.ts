/**
 * Calibration validation on independent targets (never used for fitting).
 * Every number in the report is measured from gaze predictions — nothing is
 * estimated or invented.
 */
import { gradeQuality, type CalibrationQuality, type Viewport } from '../utils/calibration';
import type { Point2 } from '../utils/gazeEstimator';
import type { FrameFeatures } from '../tracking/eyeFeatureExtractor';
import { median } from '../utils/smoothing';
import type { CalibrationStep, Session } from './calibrationEngine';

export interface ValidationRecord {
  step: CalibrationStep;
  /** Unfiltered fused predictions, normalised viewport units. */
  predictions: Point2[];
  /** The validated frames themselves (features only), so predictions can be recomputed with a later model. */
  frames?: FrameFeatures[];
}

export interface KeySize {
  w: number;
  h: number;
}

/** V5: the full keyboard always stays; the remedies are larger keys or a larger display. */
export type TypingRecommendation = 'qwerty' | 'large-keys' | 'larger-display';

export interface QualityReport {
  quality: CalibrationQuality;
  samples: number;
  meanErrorPx: number;
  medianErrorPx: number;
  rmseErrorPx: number;
  p90ErrorPx: number;
  /** Mean error as % of the screen diagonal. */
  normalizedErrorPct: number;
  /** Median RMS scatter of predictions around their own centre while fixating (px). */
  stabilityPx: number;
  /** Fraction of neutral predictions that would land on a key centred on the target. */
  hitRate: number;
  hitRateLarge: number;
  /** Hit rate if the keys were 2.2× larger (≈ a display twice the size / sitting closer). */
  hitRateDoubleSize: number;
  /** Mean error during head-movement validation, or null if not measured. */
  headMotionErrorPx: number | null;
  headMotionHitRate: number | null;
  keySize: KeySize;
  recommendation: TypingRecommendation;
  perTarget: Array<{ target: Point2; session: Session; meanErrorPx: number; bias: Point2; problem: boolean }>;
  problems: string[];
}

const errPx = (p: Point2, t: Point2, vp: Viewport) => Math.hypot((p.x - t.x) * vp.width, (p.y - t.y) * vp.height);

function hit(p: Point2, t: Point2, vp: Viewport, key: KeySize, scale: number) {
  return Math.abs((p.x - t.x) * vp.width) <= (key.w * scale) / 2 && Math.abs((p.y - t.y) * vp.height) <= (key.h * scale) / 2;
}

/** Target size multipliers: the larger-keys layout, and keys about twice the size (larger display). */
export const LARGE_KEY_SCALE = 1.35;
export const DOUBLE_KEY_SCALE = 2.2;

export function buildQualityReport(records: ValidationRecord[], vp: Viewport, keySize: KeySize): QualityReport {
  const neutral = records.filter((r) => r.step.session === 'neutral' && r.predictions.length > 0);
  const motion = records.filter((r) => r.step.session !== 'neutral' && r.predictions.length > 0);
  const diag = Math.hypot(vp.width, vp.height) || 1;

  const nErr = neutral.flatMap((r) => r.predictions.map((p) => errPx(p, r.step.target, vp)));
  const sorted = [...nErr].sort((a, b) => a - b);
  const mean = nErr.reduce((s, e) => s + e, 0) / Math.max(nErr.length, 1);
  const rmse = Math.sqrt(nErr.reduce((s, e) => s + e * e, 0) / Math.max(nErr.length, 1));
  const p90 = sorted.length ? sorted[Math.floor(0.9 * (sorted.length - 1))] : 0;

  const scatter = neutral.map((r) => {
    const cx = r.predictions.reduce((s, p) => s + p.x, 0) / r.predictions.length;
    const cy = r.predictions.reduce((s, p) => s + p.y, 0) / r.predictions.length;
    return Math.sqrt(r.predictions.reduce((s, p) => s + ((p.x - cx) * vp.width) ** 2 + ((p.y - cy) * vp.height) ** 2, 0) / r.predictions.length);
  });

  const rate = (recs: ValidationRecord[], scale: number) => {
    const all = recs.flatMap((r) => r.predictions.map((p) => hit(p, r.step.target, vp, keySize, scale)));
    return all.length ? all.filter(Boolean).length / all.length : 0;
  };
  const hitRate = rate(neutral, 1);
  const hitRateLarge = rate(neutral, LARGE_KEY_SCALE);
  const hitRateDoubleSize = rate(neutral, DOUBLE_KEY_SCALE);

  const mErr = motion.flatMap((r) => r.predictions.map((p) => errPx(p, r.step.target, vp)));
  const headMotionErrorPx = mErr.length ? mErr.reduce((s, e) => s + e, 0) / mErr.length : null;
  const headMotionHitRate = motion.length ? rate(motion, 1) : null;

  const perTargetRaw = records
    .filter((r) => r.predictions.length > 0)
    .map((r) => {
      const errs = r.predictions.map((p) => errPx(p, r.step.target, vp));
      const bias = {
        x: (r.predictions.reduce((s, p) => s + p.x, 0) / r.predictions.length - r.step.target.x) * vp.width,
        y: (r.predictions.reduce((s, p) => s + p.y, 0) / r.predictions.length - r.step.target.y) * vp.height,
      };
      return { target: r.step.target, session: r.step.session, meanErrorPx: errs.reduce((s, e) => s + e, 0) / errs.length, bias };
    });
  const medTarget = median(perTargetRaw.filter((t) => t.session === 'neutral').map((t) => t.meanErrorPx)) || mean;
  const perTarget = perTargetRaw.map((t) => ({
    ...t,
    problem: t.session === 'neutral' && t.meanErrorPx > Math.max(1.6 * medTarget, Math.min(keySize.w, keySize.h) * 0.6),
  }));

  const normalizedErrorPct = (mean / diag) * 100;
  const recommendation: TypingRecommendation = hitRate >= 0.8 ? 'qwerty' : hitRateLarge >= 0.8 ? 'large-keys' : 'larger-display';

  const problems: string[] = [];
  const stabilityPx = scatter.length ? median(scatter) : 0;
  const meanBias = perTarget.filter((t) => t.session === 'neutral');
  const avgBias = meanBias.length
    ? {
        x: meanBias.reduce((s, t) => s + t.bias.x, 0) / meanBias.length,
        y: meanBias.reduce((s, t) => s + t.bias.y, 0) / meanBias.length,
      }
    : { x: 0, y: 0 };
  if (stabilityPx > Math.min(keySize.w, keySize.h) * 0.35)
    problems.push('The gaze estimate is jittery while fixating. Brighter, even lighting on your face usually helps most; a higher camera resolution can help too.');
  if (Math.hypot(avgBias.x, avgBias.y) > mean * 0.6 && mean > 40)
    problems.push('Most targets are off in the same direction. A quick drift check (look at one dot) can remove this offset.');
  if (headMotionErrorPx !== null && headMotionErrorPx > mean * 1.6)
    problems.push('Accuracy drops noticeably when your head moves. Recalibrate with the head-movement step, or keep your head steadier.');
  if (perTarget.some((t) => t.problem))
    problems.push('Some screen regions are much less accurate than others — you can recalibrate just those regions.');
  if (recommendation === 'large-keys') problems.push('Accuracy is closer to the size of a large key than a normal key — enable Large keys.');
  if (recommendation === 'larger-display')
    problems.push('The measured gaze error is larger than a key on this screen. A larger display (or sitting closer), the camera at eye level and even front lighting are recommended — typing on keys smaller than the gaze error produces wrong letters.');

  let quality = gradeQuality(normalizedErrorPct);
  if (hitRateLarge < 0.5 && quality !== 'poor') quality = 'fair';

  return {
    quality,
    samples: nErr.length,
    meanErrorPx: mean,
    medianErrorPx: median(nErr) || 0,
    rmseErrorPx: rmse,
    p90ErrorPx: p90,
    normalizedErrorPct,
    stabilityPx,
    hitRate,
    hitRateLarge,
    hitRateDoubleSize,
    headMotionErrorPx,
    headMotionHitRate,
    keySize,
    recommendation,
    perTarget,
    problems,
  };
}
