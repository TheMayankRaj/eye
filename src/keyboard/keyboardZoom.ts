/**
 * Keyboard zoom (pure logic).
 *
 * When direct key selection stays ambiguous — the gaze rests steadily between
 * two or more keys — an enlarged view of the 3–6 nearest keys is offered so the
 * user can pick the intended one with a large target.
 *
 * It never triggers during saccades or unstable gaze, never while a key is
 * actively being dwelt on (so the layout does not change under a dwell), and
 * not again immediately after it was closed.
 */
import type { Point2 } from '../utils/gazeEstimator';
import type { TargetRect } from './keyTargetScoring';

export interface ZoomConfig {
  enabled: boolean;
  /** Ambiguous, steady fixation required before zooming. */
  delayMs: number;
  /** Quiet period after a zoom closes. */
  cooldownMs: number;
  minKeys: number;
  maxKeys: number;
}

export const DEFAULT_ZOOM: ZoomConfig = { enabled: true, delayMs: 600, cooldownMs: 900, minKeys: 3, maxKeys: 6 };

export interface ZoomInput {
  now: number;
  ambiguous: boolean;
  fixating: boolean;
  /** Dwell progress on any candidate (zoom only while nothing is being dwelt on). */
  dwellProgress: number;
  /** Ids of the best-scoring nearby items, best first. */
  ranked: string[];
  isZoomable: (id: string) => boolean;
}

export class ZoomTrigger {
  private since: number | null = null;
  private quietUntil = 0;
  constructor(public config: ZoomConfig = DEFAULT_ZOOM) {}

  reset() {
    this.since = null;
  }

  /** Call when a zoom view closes. */
  closed(now: number) {
    this.since = null;
    this.quietUntil = now + this.config.cooldownMs;
  }

  /** Returns true on the frame the zoom should open. */
  update(z: ZoomInput): boolean {
    const c = this.config;
    const zoomable = z.ranked.slice(0, 2).filter(z.isZoomable).length >= 2;
    const eligible = c.enabled && z.now >= this.quietUntil && z.ambiguous && z.fixating && z.dwellProgress < 0.05 && zoomable;
    if (!eligible) {
      this.since = null;
      return false;
    }
    this.since ??= z.now;
    if (z.now - this.since >= c.delayMs) {
      this.since = null;
      this.quietUntil = z.now + c.cooldownMs;
      return true;
    }
    return false;
  }
}

/** The 3–6 zoomable keys nearest to the fixation point, in reading order. */
export function pickZoomKeys(rects: TargetRect[], at: Point2, isZoomable: (id: string) => boolean, cfg: ZoomConfig = DEFAULT_ZOOM): TargetRect[] {
  const keys = rects.filter((r) => isZoomable(r.id));
  if (!keys.length) return [];
  const pitch = Math.min(...keys.map((r) => r.width));
  const ranked = keys
    .map((r) => ({ r, d: Math.hypot(r.left + r.width / 2 - at.x, r.top + r.height / 2 - at.y) }))
    .sort((a, b) => a.d - b.d);
  const within = ranked.filter((k, i) => i < cfg.minKeys || k.d <= pitch * 1.6).slice(0, cfg.maxKeys);
  return within.map((k) => k.r).sort((a, b) => a.top - b.top || a.left - b.left);
}
