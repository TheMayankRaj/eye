/**
 * Adaptive EMA (V4 filter comparison, spec §11): the smoothing weight follows
 * the gaze speed — heavy smoothing while the eyes are still, almost none
 * during a saccade — so it does not keep the previous key alive through lag.
 *
 *   α = αmin + (αmax − αmin) · clamp((speed − vLow) / (vHigh − vLow), 0, 1)
 *
 * Speeds are in px/s of the raw input. Uses the real frame interval.
 */
import type { Point2 } from '../utils/gazeEstimator';

export interface AdaptiveEmaParams {
  /** Weight of the new sample when still (per 33 ms frame). */
  alphaMin: number;
  /** Weight of the new sample at saccade speed. */
  alphaMax: number;
  vLow: number;
  vHigh: number;
}

export const DEFAULT_ADAPTIVE_EMA: AdaptiveEmaParams = { alphaMin: 0.12, alphaMax: 0.9, vLow: 300, vHigh: 2400 };

export class AdaptiveEma2D {
  private p: Point2 | null = null;
  private last: Point2 | null = null;
  private lastT: number | null = null;
  private speed = 0;
  constructor(public params: AdaptiveEmaParams = DEFAULT_ADAPTIVE_EMA) {}

  reset() {
    this.p = null;
    this.last = null;
    this.lastT = null;
    this.speed = 0;
  }

  filter(z: Point2, tMs: number): Point2 {
    if (!this.p || this.lastT === null || tMs <= this.lastT || !this.last) {
      this.p = { ...z };
      this.last = { ...z };
      this.lastT = tMs;
      return { ...z };
    }
    const dt = Math.min((tMs - this.lastT) / 1000, 0.25);
    const v = Math.hypot(z.x - this.last.x, z.y - this.last.y) / Math.max(dt, 1e-3);
    this.speed = 0.5 * this.speed + 0.5 * v;
    const { alphaMin, alphaMax, vLow, vHigh } = this.params;
    const k = Math.min(Math.max((this.speed - vLow) / (vHigh - vLow), 0), 1);
    // Frame-rate independent: α is defined per 33 ms frame.
    const a33 = alphaMin + (alphaMax - alphaMin) * k;
    const a = 1 - Math.pow(1 - a33, (dt * 1000) / 33.3);
    this.p = { x: this.p.x + a * (z.x - this.p.x), y: this.p.y + a * (z.y - this.p.y) };
    this.last = { ...z };
    this.lastT = tMs;
    return { ...this.p };
  }
}
