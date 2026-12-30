/**
 * Snap to Item — target scoring that decides WHICH item the user intends,
 * separately from the measured gaze (which is never modified).
 *
 * score = 0.55 · proximity  (Gaussian on distance to the item centre, in half-sizes)
 *       + 0.45 · overlap    (share of recent gaze samples inside the item)
 *       + hysteresis bonus  (current candidate; grows with dwell progress = candidate lock)
 * scaled by tracking confidence.
 *
 * - A new candidate must beat the runner-up by a margin (adjacent-key
 *   rejection); otherwise the result is "ambiguous" and selection waits for
 *   more evidence instead of guessing.
 * - A new candidate must be near the gaze: looking at empty space never
 *   selects the nearest item.
 */
import type { Point2 } from '../utils/gazeEstimator';

export interface TargetRect {
  id: string;
  left: number;
  top: number;
  width: number;
  height: number;
}

export interface ScoringConfig {
  minScore: number;
  /** Required lead of the winner over the runner-up. */
  margin: number;
  /** Bonus for the current candidate (hysteresis). */
  stickiness: number;
  /** Extra bonus for the current candidate at full dwell progress (candidate lock). */
  lockBonus: number;
  /** Current candidate is kept while its score stays above this. */
  keepScore: number;
  /** A NEW candidate's centre must be within this many half-sizes of the gaze. */
  emptyLimit: number;
  /** Allow the interaction cursor to snap to the item centre. */
  snapping: boolean;
  snapConfidence: number;
}

export const DEFAULT_SCORING: ScoringConfig = {
  minScore: 0.42,
  margin: 0.1,
  stickiness: 0.15,
  lockBonus: 0.2,
  keepScore: 0.28,
  emptyLimit: 1.4,
  snapping: true,
  snapConfidence: 0.6,
};

export interface ScoringInput {
  point: Point2;
  /** Recent filtered gaze points (fixation window). */
  recent: Point2[];
  confidence: number;
  previousId: string | null;
  /** Dwell progress on the previous candidate (0–1): strengthens the lock. */
  progress?: number;
}

export interface ScoreResult {
  candidateId: string | null;
  ambiguous: boolean;
  /** Interaction cursor point: item centre when snapping is justified, else the gaze point. */
  interactionPoint: Point2;
  snapped: boolean;
  scores: Array<{ id: string; score: number }>;
}

const centre = (r: TargetRect) => ({ x: r.left + r.width / 2, y: r.top + r.height / 2 });

/** Distance from the item centre in half-sizes (1 = on the edge). */
export function normalizedDistance(rect: TargetRect, p: Point2): number {
  const c = centre(rect);
  return Math.hypot((p.x - c.x) / (rect.width / 2), (p.y - c.y) / (rect.height / 2));
}

export function scoreTarget(rect: TargetRect, input: ScoringInput): number {
  const dn = normalizedDistance(rect, input.point);
  const proximity = Math.exp(-0.5 * (dn / 1.1) ** 2);
  const pts = input.recent.length ? input.recent : [input.point];
  let inside = 0;
  for (const p of pts) {
    if (p.x >= rect.left && p.x <= rect.left + rect.width && p.y >= rect.top && p.y <= rect.top + rect.height) inside++;
  }
  const overlap = inside / pts.length;
  return 0.55 * proximity + 0.45 * overlap;
}

export function chooseTarget(rects: TargetRect[], input: ScoringInput, cfg: ScoringConfig = DEFAULT_SCORING): ScoreResult {
  const confFactor = 0.5 + 0.5 * Math.min(Math.max(input.confidence, 0), 1);
  const lock = cfg.stickiness + cfg.lockBonus * Math.min(Math.max(input.progress ?? 0, 0), 1);
  const scores = rects
    .map((r) => ({
      id: r.id,
      rect: r,
      score: (scoreTarget(r, input) + (r.id === input.previousId ? lock : 0)) * confFactor,
    }))
    .sort((a, b) => b.score - a.score);

  const top = scores[0];
  const second = scores[1];
  const out = (candidateId: string | null, ambiguous: boolean): ScoreResult => {
    const rect = scores.find((s) => s.id === candidateId)?.rect;
    const snap = !!(cfg.snapping && rect && input.confidence >= cfg.snapConfidence);
    return {
      candidateId,
      ambiguous,
      interactionPoint: snap ? centre(rect!) : input.point,
      snapped: snap,
      scores: scores.slice(0, 6).map(({ id, score }) => ({ id, score })),
    };
  };

  if (!top) return out(null, false);
  const prev = scores.find((s) => s.id === input.previousId);
  const nearGaze = (r: TargetRect) => normalizedDistance(r, input.point) <= cfg.emptyLimit;

  if (top.score >= cfg.minScore && (!second || top.score - second.score >= cfg.margin)) {
    if (top.id === input.previousId || nearGaze(top.rect)) return out(top.id, false);
  }
  // No clear winner: keep the current candidate if it is still plausible.
  if (prev && prev.score >= cfg.keepScore - 0.08 * (input.progress ?? 0)) return out(prev.id, false);
  if (top.score >= cfg.minScore && nearGaze(top.rect)) return out(null, true);
  return out(null, false);
}
