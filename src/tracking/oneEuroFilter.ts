/**
 * One Euro Filter (Casiez, Roussel & Vogel, CHI 2012): a first-order low-pass
 * filter whose cutoff frequency rises with speed. Slow movements (fixations)
 * are smoothed heavily; fast movements (saccades) pass with little lag.
 * Uses real timestamps, so it is independent of frame rate.
 */
import type { Point2 } from '../utils/gazeEstimator';

export interface OneEuroParams {
  /** Cutoff (Hz) at zero speed — lower = smoother fixations. */
  minCutoff: number;
  /** Speed coefficient — higher = less lag during fast movement. */
  beta: number;
  /** Cutoff (Hz) for the derivative estimate. */
  dCutoff: number;
}

/**
 * Defaults chosen from a parameter sweep on simulated webcam gaze noise
 * (σ ≈ 20 px per axis at 30 fps, see tests/filters.test.ts): at these values the
 * filter shows both less fixation jitter and less saccade lag than the V1 EMA.
 * beta is in 1/(px/s), so higher values quickly let jitter open the filter.
 */
export const DEFAULT_ONE_EURO: OneEuroParams = { minCutoff: 0.5, beta: 0.001, dCutoff: 1.0 };

const alpha = (cutoff: number, dt: number) => {
  const tau = 1 / (2 * Math.PI * cutoff);
  return 1 / (1 + tau / dt);
};

export class OneEuroFilter {
  private x: number | null = null;
  private dx = 0;
  private t: number | null = null;
  constructor(public params: OneEuroParams = DEFAULT_ONE_EURO) {}

  /** @param value sample  @param tMs timestamp in milliseconds */
  filter(value: number, tMs: number): number {
    if (this.x === null || this.t === null) {
      this.x = value;
      this.t = tMs;
      this.dx = 0;
      return value;
    }
    const dt = (tMs - this.t) / 1000;
    if (!(dt > 0)) return this.x;
    this.t = tMs;
    // Large gaps (dropped frames): don't extrapolate a stale derivative.
    const effDt = Math.min(dt, 0.2);
    const rawDx = (value - this.x) / effDt;
    this.dx += alpha(this.params.dCutoff, effDt) * (rawDx - this.dx);
    const cutoff = this.params.minCutoff + this.params.beta * Math.abs(this.dx);
    this.x += alpha(cutoff, effDt) * (value - this.x);
    return this.x;
  }

  reset() {
    this.x = null;
    this.t = null;
    this.dx = 0;
  }
}

/** 2D One Euro filter; speed is computed on the vector magnitude so x/y stay coupled. */
export class OneEuroFilter2D {
  private fx: OneEuroFilter;
  private fy: OneEuroFilter;
  private last: Point2 | null = null;
  private lastT: number | null = null;
  private speed = 0;
  constructor(public params: OneEuroParams = DEFAULT_ONE_EURO) {
    this.fx = new OneEuroFilter(params);
    this.fy = new OneEuroFilter(params);
  }

  setParams(p: OneEuroParams) {
    this.params = p;
    this.fx.params = p;
    this.fy.params = p;
  }

  filter(p: Point2, tMs: number): Point2 {
    // Share one speed estimate between axes (prevents diagonal lag asymmetry).
    if (this.last && this.lastT !== null && tMs > this.lastT) {
      const dt = Math.min((tMs - this.lastT) / 1000, 0.2);
      const v = Math.hypot(p.x - this.last.x, p.y - this.last.y) / dt;
      this.speed += alpha(this.params.dCutoff, dt) * (v - this.speed);
    }
    this.last = p;
    this.lastT = tMs;
    const cutoffBoost = this.params.beta * this.speed;
    const px = { ...this.params, beta: 0, minCutoff: this.params.minCutoff + cutoffBoost };
    this.fx.params = px;
    this.fy.params = px;
    return { x: this.fx.filter(p.x, tMs), y: this.fy.filter(p.y, tMs) };
  }

  reset() {
    this.fx.reset();
    this.fy.reset();
    this.last = null;
    this.lastT = null;
    this.speed = 0;
  }
}

/**
 * Rejects single-frame outliers before filtering. A large jump is held back
 * for one frame; it is accepted only if the next sample confirms it (a real
 * saccade lands and stays), otherwise it is discarded as a glitch.
 */
export class OutlierGate {
  private lastAccepted: Point2 | null = null;
  private pending: { p: Point2; t: number } | null = null;
  constructor(public jumpThreshold: number, private maxPendingMs = 120) {}

  push(p: Point2, t: number): Point2 | null {
    if (!this.lastAccepted) {
      this.lastAccepted = p;
      return p;
    }
    const d = Math.hypot(p.x - this.lastAccepted.x, p.y - this.lastAccepted.y);
    if (d <= this.jumpThreshold) {
      this.pending = null;
      this.lastAccepted = p;
      return p;
    }
    if (this.pending && t - this.pending.t <= this.maxPendingMs) {
      const dp = Math.hypot(p.x - this.pending.p.x, p.y - this.pending.p.y);
      if (dp <= this.jumpThreshold * 0.6) {
        this.pending = null;
        this.lastAccepted = p;
        return p;
      }
    }
    this.pending = { p, t };
    return null;
  }

  reset() {
    this.lastAccepted = null;
    this.pending = null;
  }
}
