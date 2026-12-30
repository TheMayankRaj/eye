/**
 * Natural blink rejection.
 *
 * Webcam iris landmarks are dragged by the eyelids: as the lids close, the
 * estimated gaze typically drops toward the keys below. The guard therefore
 *   - detects a blink EARLY from three cues: eyelid openness relative to the
 *     user's own baseline, MediaPipe eyeBlink blendshapes, and a rapid drop in
 *     openness between frames (temporal consistency);
 *   - holds the last gaze point from a fully-open frame shortly before the onset
 *     (look-back), so the closing frames never move the cursor to another key;
 *   - requires a few good frames after the eyes reopen before gaze is trusted;
 *   - classifies closures longer than the grace window as an extended closure,
 *     which cancels any selection and needs a short recovery period.
 * The guard never produces a click — blinking is not an input.
 */
import type { Point2 } from '../utils/gazeEstimator';

export interface BlinkGuardConfig {
  /** Closures longer than this are "extended" (cancel the active selection). */
  graceMs: number;
  /** Openness (ratio to the personal baseline) below which the lids are closing. */
  closingRatio: number;
  /** Openness ratio required to count as open again. */
  openRatio: number;
  /** eyeBlink blendshape score above which a blink is in progress. */
  blinkScore: number;
  /** Openness drop rate (baseline ratios per second) that marks a blink onset early. */
  dropRate: number;
  /** Consecutive good frames required after reopening. */
  reopenFrames: number;
  /** After an extended closure: steady open-eye time required before selection resumes. */
  recoveryMs: number;
  /** How far back to look for the last fully-open gaze point at blink onset. */
  lookbackMs: number;
}

export const DEFAULT_BLINK_GUARD: BlinkGuardConfig = {
  graceMs: 300,
  closingRatio: 0.72,
  openRatio: 0.82,
  blinkScore: 0.42,
  dropRate: 2.5,
  reopenFrames: 2,
  recoveryMs: 350,
  lookbackMs: 160,
};

export type BlinkPhase = 'open' | 'blink' | 'closed' | 'recovering';

export interface LidSignal {
  /** Openness ratio of the more open visible eye (1 = normally open), or null if unknown. */
  ratio: number | null;
  /** eyeBlink blendshape score of the more open eye, or NaN if unavailable. */
  score: number;
}

export interface BlinkUpdate {
  phase: BlinkPhase;
  /** Gaze point to hold while the eyes are (or were just) closed. */
  holdPoint: Point2 | null;
  /** Duration of the current closure. */
  closedMs: number;
  /** True on the first frame after a blink in which gaze may be used again. */
  reopened: boolean;
}

interface HistoryEntry {
  t: number;
  ratio: number;
  point: Point2;
}

export class BlinkGuard {
  config: BlinkGuardConfig;
  phase: BlinkPhase = 'open';
  private start = 0;
  private hold: Point2 | null = null;
  private good = 0;
  private goodSince: number | null = null;
  private prev: { t: number; ratio: number } | null = null;
  private history: HistoryEntry[] = [];
  /** Counters for diagnostics / benchmarks. */
  stats = { blinks: 0, extended: 0 };

  constructor(config: Partial<BlinkGuardConfig> = {}) {
    this.config = { ...DEFAULT_BLINK_GUARD, ...config };
  }

  reset() {
    this.phase = 'open';
    this.hold = null;
    this.good = 0;
    this.goodSince = null;
    this.prev = null;
    this.history = [];
  }

  /** Record the gaze point shown for an open-eye frame (used for the look-back). */
  record(t: number, point: Point2 | null, ratio: number | null) {
    if (!point || ratio === null) return;
    this.history.push({ t, ratio, point });
    while (this.history.length && t - this.history[0].t > this.config.lookbackMs + 200) this.history.shift();
  }

  private holdPointAt(onset: number): Point2 | null {
    const c = this.config;
    const recent = this.history.filter((h) => h.t >= onset - c.lookbackMs - 200);
    // The latest frame that was clearly open and not part of the closing movement.
    for (let i = recent.length - 1; i >= 0; i--) {
      if (recent[i].ratio >= c.openRatio && recent[i].t <= onset - 30) return recent[i].point;
    }
    return recent[0]?.point ?? this.history.at(-1)?.point ?? null;
  }

  update(t: number, lid: LidSignal): BlinkUpdate {
    const c = this.config;
    const score = Number.isFinite(lid.score) ? lid.score : 0;
    const ratio = lid.ratio;
    const drop = this.prev && ratio !== null && t > this.prev.t ? ((this.prev.ratio - ratio) * 1000) / (t - this.prev.t) : 0;
    if (ratio !== null) this.prev = { t, ratio };

    const closing = ratio !== null && (ratio < c.closingRatio || (drop > c.dropRate && ratio < 0.92));
    const isOpen = ratio !== null && ratio >= c.openRatio && score < c.blinkScore * 0.8;
    const blinking = closing || score > c.blinkScore;

    if (this.phase === 'open') {
      if (!blinking) return { phase: 'open', holdPoint: null, closedMs: 0, reopened: false };
      this.phase = 'blink';
      this.start = t;
      this.good = 0;
      this.hold = this.holdPointAt(t);
      this.stats.blinks++;
    }

    const closedMs = t - this.start;
    if (this.phase === 'blink' && closedMs > c.graceMs && !isOpen) {
      this.phase = 'closed';
      this.stats.extended++;
    }

    if (isOpen) this.good++;
    else this.good = 0;

    if (this.phase === 'blink' && this.good >= c.reopenFrames) {
      this.phase = 'open';
      return { phase: 'open', holdPoint: this.hold, closedMs, reopened: true };
    }
    if (this.phase === 'closed' && this.good >= c.reopenFrames) {
      this.phase = 'recovering';
      this.goodSince = t;
    }
    if (this.phase === 'recovering') {
      if (!isOpen) {
        this.phase = 'closed';
        this.goodSince = null;
      } else if (t - (this.goodSince ?? t) >= c.recoveryMs) {
        this.phase = 'open';
        return { phase: 'open', holdPoint: this.hold, closedMs, reopened: true };
      }
    }
    return { phase: this.phase, holdPoint: this.hold, closedMs, reopened: false };
  }
}
