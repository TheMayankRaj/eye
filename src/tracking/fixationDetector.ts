/**
 * Fixation / saccade classification from gaze velocity (I-VT) and spatial
 * dispersion over a short time window (I-DT). Thresholds are expressed as
 * fractions of the screen diagonal so they work on any display size.
 */
import type { Point2 } from '../utils/gazeEstimator';

export type EyeMovementState = 'fixation' | 'saccade' | 'unstable' | 'blink' | 'lost';

export interface FixationConfig {
  /** Window for the dispersion test. */
  windowMs: number;
  /** Speed above this (screen diagonals per second) is a saccade. */
  saccadeVelocity: number;
  /** Max dispersion ((maxX−minX)+(maxY−minY)) within the window, in screen diagonals. */
  fixationDispersion: number;
  /** Stable time required before a fixation is confirmed. */
  minFixationMs: number;
}

export const DEFAULT_FIXATION: FixationConfig = {
  windowMs: 160,
  saccadeVelocity: 0.75,
  fixationDispersion: 0.045,
  minFixationMs: 120,
};

export interface FixationState {
  state: EyeMovementState;
  /** Duration of the current fixation (0 if none). */
  durationMs: number;
  /** Dispersion in pixels over the window. */
  dispersionPx: number;
  /** Smoothed speed in pixels per second. */
  velocityPx: number;
  centroid: Point2 | null;
  /** Points inside the window (for key-target scoring). */
  recent: Point2[];
}

interface Sample {
  p: Point2;
  t: number;
}

export class FixationDetector {
  private samples: Sample[] = [];
  private fixationStart: number | null = null;
  private velocity = 0;
  private diag = 1000;
  constructor(public config: FixationConfig = DEFAULT_FIXATION) {}

  setViewport(width: number, height: number) {
    this.diag = Math.hypot(width, height) || 1000;
  }

  reset() {
    this.samples = [];
    this.fixationStart = null;
    this.velocity = 0;
  }

  update(p: Point2 | null, t: number, status: 'ok' | 'blink' | 'lost' = 'ok'): FixationState {
    if (status === 'lost' || !p) {
      this.reset();
      return { state: 'lost', durationMs: 0, dispersionPx: 0, velocityPx: 0, centroid: null, recent: [] };
    }
    if (status === 'blink') {
      // Freeze: neither extend nor break the current fixation.
      const recent = this.samples.map((s) => s.p);
      return { state: 'blink', durationMs: 0, dispersionPx: 0, velocityPx: 0, centroid: recent.at(-1) ?? null, recent };
    }

    const prev = this.samples.at(-1);
    if (prev && t > prev.t) {
      const dt = Math.min((t - prev.t) / 1000, 0.2);
      const v = Math.hypot(p.x - prev.p.x, p.y - prev.p.y) / dt;
      this.velocity = this.velocity * 0.4 + v * 0.6;
    }
    this.samples.push({ p, t });
    while (this.samples.length && t - this.samples[0].t > this.config.windowMs) this.samples.shift();

    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, sx = 0, sy = 0;
    for (const s of this.samples) {
      minX = Math.min(minX, s.p.x);
      maxX = Math.max(maxX, s.p.x);
      minY = Math.min(minY, s.p.y);
      maxY = Math.max(maxY, s.p.y);
      sx += s.p.x;
      sy += s.p.y;
    }
    const dispersionPx = maxX - minX + (maxY - minY);
    const centroid = { x: sx / this.samples.length, y: sy / this.samples.length };
    const recent = this.samples.map((s) => s.p);

    let state: EyeMovementState;
    if (this.velocity > this.config.saccadeVelocity * this.diag) {
      state = 'saccade';
      this.fixationStart = null;
    } else if (dispersionPx <= this.config.fixationDispersion * this.diag) {
      this.fixationStart ??= this.samples[0].t;
      state = t - this.fixationStart >= this.config.minFixationMs ? 'fixation' : 'unstable';
    } else {
      state = 'unstable';
      this.fixationStart = null;
    }
    const durationMs = state === 'fixation' && this.fixationStart !== null ? t - this.fixationStart : 0;
    return { state, durationMs, dispersionPx, velocityPx: this.velocity, centroid, recent };
  }
}
