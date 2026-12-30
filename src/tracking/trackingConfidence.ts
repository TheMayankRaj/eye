/**
 * Per-eye tracking quality (0–1) from measurable cues. Used to weight the
 * binocular fusion, to detect blinks / partially closed eyes, and to block
 * dwell selection when tracking is unreliable.
 */
import type { EyeFeatures } from './eyeFeatureExtractor';

export interface EyeQuality {
  confidence: number;
  closed: boolean;
  /** Openness relative to the user's baseline (1 = normally open). */
  openRatio: number;
  reasons: string[];
}

export const DEFAULT_OPENNESS = 0.28;

const ramp = (x: number, lo: number, hi: number) => Math.min(Math.max((x - lo) / (hi - lo), 0), 1);

export function eyeQuality(eye: EyeFeatures | null, baselineOpenness: number | null, blinkScore: number): EyeQuality {
  if (!eye) return { confidence: 0, closed: false, openRatio: 0, reasons: ['eye not resolved'] };
  const base = baselineOpenness && baselineOpenness > 0 ? baselineOpenness : DEFAULT_OPENNESS;
  const openRatio = eye.openness / base;
  const reasons: string[] = [];

  const blinkKnown = Number.isFinite(blinkScore);
  const closed = openRatio < 0.5 || (blinkKnown && blinkScore > 0.55);
  // Partially closed eyes are unreliable well before they count as closed.
  const qOpen = ramp(openRatio, 0.45, 0.8);
  const qBlink = blinkKnown ? 1 - ramp(blinkScore, 0.3, 0.6) : 1;
  // Small eyes in the image (far from camera) have few iris pixels.
  const qSize = ramp(eye.widthPx, 9, 22);
  // Eye turned away from the camera (large head yaw) → foreshortened, less reliable.
  const qFore = ramp(eye.foreshortening, 0.45, 0.75);
  // Iris geometry must be plausible inside the eye opening.
  const qBounds = eye.h > 0.08 && eye.h < 0.92 && Math.abs(eye.v) < 0.35 ? 1 : 0.35;

  if (qOpen < 0.6) reasons.push('eye partly closed');
  if (qBlink < 0.6) reasons.push('blink');
  if (qSize < 0.6) reasons.push('eye small in image');
  if (qFore < 0.6) reasons.push('eye turned away');
  if (qBounds < 1) reasons.push('implausible iris position');

  const confidence = closed ? 0 : qOpen * qBlink * qBounds * Math.min(qSize, qFore);
  return { confidence, closed, openRatio, reasons };
}

/** Running median of recent values (e.g. eye openness before calibration). */
export class RunningMedian {
  private values: number[] = [];
  constructor(private size = 90) {}
  push(v: number) {
    if (!Number.isFinite(v)) return;
    this.values.push(v);
    if (this.values.length > this.size) this.values.shift();
  }
  get(): number | null {
    if (this.values.length < 10) return null;
    const s = [...this.values].sort((a, b) => a - b);
    return s[s.length >> 1];
  }
}
