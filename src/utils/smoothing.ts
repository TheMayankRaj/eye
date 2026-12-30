/**
 * Lightweight smoothing filters for the gaze cursor.
 *
 * Pipeline: moving median (removes single-frame landmark glitches)
 *        → exponential moving average (removes jitter)
 *        with a "saccade" bypass so large, intentional eye jumps are not lagged.
 */
import type { Point2 } from './gazeEstimator';

export function median(values: number[]): number {
  if (values.length === 0) return NaN;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

export const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

/** Scalar exponential moving average. alpha = weight of the newest value (0–1]. */
export class EmaFilter {
  private value: number | null = null;
  constructor(public alpha: number) {}
  next(v: number): number {
    this.value = this.value === null ? v : this.value + this.alpha * (v - this.value);
    return this.value;
  }
  reset() {
    this.value = null;
  }
}

/** 2D moving median over the last `size` points (per axis). */
export class MedianFilter2D {
  private xs: number[] = [];
  private ys: number[] = [];
  constructor(private size = 5) {}
  next(p: Point2): Point2 {
    this.xs.push(p.x);
    this.ys.push(p.y);
    if (this.xs.length > this.size) {
      this.xs.shift();
      this.ys.shift();
    }
    return { x: median(this.xs), y: median(this.ys) };
  }
  reset() {
    this.xs = [];
    this.ys = [];
  }
}

export interface GazeSmootherOptions {
  /** 0 = no smoothing, 1 = maximum smoothing. */
  smoothing?: number;
  medianWindow?: number;
  /** Jump size (normalised screen units) treated as an intentional saccade. */
  saccadeThreshold?: number;
}

/** Map the user-facing smoothing value (0–1) to an EMA alpha. */
export function smoothingToAlpha(smoothing: number): number {
  return clamp(1 - smoothing * 0.92, 0.06, 1);
}

export class GazeSmoother {
  private median: MedianFilter2D;
  private current: Point2 | null = null;
  private alpha: number;
  private saccadeThreshold: number;

  constructor(opts: GazeSmootherOptions = {}) {
    this.median = new MedianFilter2D(opts.medianWindow ?? 5);
    this.alpha = smoothingToAlpha(opts.smoothing ?? 0.7);
    this.saccadeThreshold = opts.saccadeThreshold ?? 0.18;
  }

  setSmoothing(smoothing: number) {
    this.alpha = smoothingToAlpha(smoothing);
  }

  next(p: Point2): Point2 {
    const m = this.median.next(p);
    if (!this.current) {
      this.current = { ...m };
      return { ...this.current };
    }
    const jump = Math.hypot(m.x - this.current.x, m.y - this.current.y);
    const a = jump > this.saccadeThreshold ? Math.max(this.alpha, 0.55) : this.alpha;
    this.current = {
      x: this.current.x + a * (m.x - this.current.x),
      y: this.current.y + a * (m.y - this.current.y),
    };
    return { ...this.current };
  }

  reset() {
    this.median.reset();
    this.current = null;
  }
}
