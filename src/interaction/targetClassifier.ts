/**
 * V4 intended-target classifier (replaces nearest-key snapping).
 *
 * Evidence, all in CSS viewport pixels:
 *   - a robust fixation centroid μ (per-axis median of the recent filtered gaze),
 *   - its uncertainty σ (dispersion of the recent samples / √n, plus a floor
 *     for residual calibration error),
 *   - the real key rectangles.
 *
 * For every nearby key the probability that the true gaze point lies inside it
 * is the Gaussian mass N(μ, σ²) over the rectangle (product of two normal CDF
 * differences). A key may ACCUMULATE dwell only if
 *   1. its probability is high enough (minProb),
 *   2. it beats the next-best key by a clear ratio (minOdds), and
 *   3. μ lies inside the key's central safe zone (safeZone × half-size), and
 *   4. most of the individual samples in the window agree (fall inside the key),
 *      so a scattered window whose median happens to land on a key is rejected.
 * The band between the safe zone and the key edge is a TRANSITION zone: the
 * current candidate is held there (no progress, no cancel), and a new key is
 * never started there. Gaze between keys never selects the nearest key.
 *
 * Nothing here modifies the measured gaze; word prediction never changes the
 * chosen target.
 */
import type { TargetRect } from '../keyboard/keyTargetScoring';
import type { Point2 } from '../utils/gazeEstimator';

export interface ClassifierConfig {
  /** Central activation region as a fraction of the half-size (0.8 → inner 80 %). */
  safeZone: number;
  /** Minimum probability that the gaze lies in the top key. */
  minProb: number;
  /** Required ratio between the top key's probability and the runner-up's. */
  minOdds: number;
  /** Floor of the positional uncertainty (px) — residual calibration error. */
  uncertaintyPx: number;
  /** Minimum samples in the fixation window before any decision. */
  minSamples: number;
  /** Fraction of window samples that must fall inside the candidate key. */
  minAgreement: number;
  /**
   * Keep holding the current candidate (no progress) while it is still the most
   * likely key with at least this probability, even if the centroid jitters just
   * past its edge. Never used to start or advance a key.
   */
  holdProb: number;
  /** Move the interaction cursor to the key centre while evidence is confirmed. */
  snapping: boolean;
}

export const DEFAULT_CLASSIFIER: ClassifierConfig = {
  // 0.7–0.85 gave the same wrong-letter rate on the tuning set; 0.8 was faster than 0.75.
  safeZone: 0.8,
  minProb: 0.6,
  minOdds: 3,
  uncertaintyPx: 12,
  minSamples: 3,
  minAgreement: 0.6,
  holdProb: 0.15,
  snapping: true,
};

export interface ClassifierInput {
  /** Latest filtered gaze (px). */
  point: Point2;
  /** Filtered gaze samples in the fixation window (px). */
  recent: Point2[];
  /** Current candidate (held in the transition zone). */
  previousId: string | null;
}

export type Zone = 'safe' | 'transition' | 'outside';

export interface ClassifierResult {
  /** Key shown as the candidate (and dwelt on). */
  candidateId: string | null;
  /** Evidence is sufficient for the candidate to accumulate dwell this frame. */
  advance: boolean;
  /** Gaze is near keys but between them / not decisive. */
  ambiguous: boolean;
  zone: Zone;
  centroid: Point2;
  sigmaPx: number;
  /** Top probabilities (descending). */
  probs: Array<{ id: string; p: number }>;
  /** Cursor point: candidate centre when snapped, otherwise the centroid. */
  interactionPoint: Point2;
  snapped: boolean;
}

/** Standard normal CDF (Abramowitz–Stegun 7.1.26 erf approximation, |error| < 1.5e-7). */
export function normalCdf(z: number): number {
  const x = Math.abs(z) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * x);
  const erf = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return z >= 0 ? 0.5 * (1 + erf) : 0.5 * (1 - erf);
}

/** Probability that a point drawn from N(μ, σ²I) lies inside the rectangle. */
export function rectProbability(r: TargetRect, mu: Point2, sigma: number): number {
  const s = Math.max(sigma, 1e-6);
  const px = normalCdf((r.left + r.width - mu.x) / s) - normalCdf((r.left - mu.x) / s);
  const py = normalCdf((r.top + r.height - mu.y) / s) - normalCdf((r.top - mu.y) / s);
  return Math.max(px, 0) * Math.max(py, 0);
}

export function zoneOf(r: TargetRect, p: Point2, safeZone: number): Zone {
  const dx = Math.abs(p.x - (r.left + r.width / 2)) / (r.width / 2);
  const dy = Math.abs(p.y - (r.top + r.height / 2)) / (r.height / 2);
  if (dx <= safeZone && dy <= safeZone) return 'safe';
  if (dx <= 1 && dy <= 1) return 'transition';
  return 'outside';
}

const median = (v: number[]) => {
  const s = [...v].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

/** Robust centroid and its standard error (px). */
export function fixationEvidence(recent: Point2[], point: Point2, floorPx: number): { centroid: Point2; sigma: number; n: number } {
  const pts = recent.length ? recent : [point];
  const centroid = { x: median(pts.map((p) => p.x)), y: median(pts.map((p) => p.y)) };
  const n = pts.length;
  const disp = n > 1 ? Math.sqrt(pts.reduce((s, p) => s + (p.x - centroid.x) ** 2 + (p.y - centroid.y) ** 2, 0) / (2 * (n - 1))) : 0;
  return { centroid, sigma: Math.sqrt(floorPx ** 2 + (disp * disp) / Math.max(n, 1)), n };
}

export function classifyTarget(rects: TargetRect[], input: ClassifierInput, cfg: ClassifierConfig = DEFAULT_CLASSIFIER): ClassifierResult {
  const { centroid, sigma, n } = fixationEvidence(input.recent, input.point, cfg.uncertaintyPx);
  const probs = rects.map((r) => ({ id: r.id, rect: r, p: rectProbability(r, centroid, sigma) })).sort((a, b) => b.p - a.p);
  const top = probs[0];
  const second = probs[1];
  const prev = input.previousId ? probs.find((x) => x.id === input.previousId) : undefined;

  const result = (candidate: (typeof probs)[number] | undefined, advance: boolean, ambiguous: boolean, zone: Zone): ClassifierResult => {
    const snapped = !!(cfg.snapping && candidate && advance);
    return {
      candidateId: candidate?.id ?? null,
      advance,
      ambiguous,
      zone,
      centroid,
      sigmaPx: sigma,
      probs: probs.slice(0, 6).map(({ id, p }) => ({ id, p })),
      interactionPoint: snapped && candidate ? { x: candidate.rect.left + candidate.rect.width / 2, y: candidate.rect.top + candidate.rect.height / 2 } : centroid,
      snapped,
    };
  };

  if (!top || n < cfg.minSamples) {
    // Not enough evidence yet: keep showing the current candidate but never advance.
    return result(prev && zoneOf(prev.rect, centroid, cfg.safeZone) !== 'outside' ? prev : undefined, false, false, 'outside');
  }

  const topZone = zoneOf(top.rect, centroid, cfg.safeZone);
  const pts = input.recent.length ? input.recent : [input.point];
  const r = top.rect;
  const agree = pts.filter((q) => q.x >= r.left && q.x <= r.left + r.width && q.y >= r.top && q.y <= r.top + r.height).length / pts.length;
  const decisive = top.p >= cfg.minProb && top.p >= cfg.minOdds * (second?.p ?? 0) && agree >= cfg.minAgreement;
  if (decisive && topZone === 'safe') return result(top, true, false, 'safe');

  // Transition zone of the current candidate: hold it (no progress, no cancel).
  // Also hold while it is still the most likely key (edge jitter), unless a
  // neighbour has become the more likely one.
  if (prev) {
    const z = zoneOf(prev.rect, centroid, cfg.safeZone);
    if (z !== 'outside') return result(prev, false, false, z);
    if (prev === top && prev.p >= cfg.holdProb) return result(prev, false, false, z);
  }
  // Inside a key but not decisive (edge, or neighbour too likely): show nothing yet, wait.
  if (topZone !== 'outside') return result(undefined, false, true, topZone);
  return result(undefined, false, top.p > 0.05, 'outside');
}
