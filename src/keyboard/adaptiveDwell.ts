/**
 * Adaptive, fixation-gated dwell controller.
 *
 * - Dwell only accumulates during a confirmed FIXATION on a candidate key.
 * - Required time adapts to tracking quality (stable/high confidence → faster,
 *   uncertain → slower); LOW confidence blocks selection entirely.
 * - Progress is accumulated as credit (dt / required), so changes in the
 *   required time never make the progress ring jump.
 * - Natural blinks freeze progress (blink time never counts); an extended eye
 *   closure ('closed') cancels it at once; sustained tracking loss cancels it.
 * - Stale gaze samples (no fresh camera frame) are treated as tracking loss.
 * - After a selection: a short global cooldown. Repeated letters are typed by
 *   keeping the gaze on the key for a longer repeat dwell (hold-to-repeat), or —
 *   if that is disabled — by looking away and back.
 */
import type { EyeMovementState } from '../tracking/fixationDetector';

export interface AdaptiveDwellConfig {
  adaptive: boolean;
  /** Fixed dwell used when adaptive is off. */
  dwellMs: number;
  fastMs: number;
  normalMs: number;
  slowMs: number;
  /** Below this confidence selection is blocked. */
  minConfidence: number;
  highConfidence: number;
  cooldownMs: number;
  /** Blinks shorter than this freeze progress; longer ones cancel. */
  blinkHoldMs: number;
  /** Tracking loss longer than this cancels progress. */
  lostCancelMs: number;
  /** Brief loss of the candidate (ambiguous / between keys) tolerated before reset. */
  leaveGraceMs: number;
  /** Gaze samples older than this are stale. */
  staleMs: number;
  allowRepeat: boolean;
  repeatFactor: number;
}

export const DEFAULT_ADAPTIVE_DWELL: AdaptiveDwellConfig = {
  adaptive: true,
  dwellMs: 1000,
  fastMs: 650,
  normalMs: 900,
  slowMs: 1350,
  minConfidence: 0.45,
  highConfidence: 0.8,
  cooldownMs: 300,
  blinkHoldMs: 500,
  lostCancelMs: 250,
  leaveGraceMs: 180,
  staleMs: 180,
  allowRepeat: true,
  repeatFactor: 1.5,
};

/** V2 defaults, used by the V2 engine in side-by-side benchmarks. */
export const V2_DWELL: Partial<AdaptiveDwellConfig> = { fastMs: 800, normalMs: 1100, slowMs: 1550, allowRepeat: false };

/** 'closed' = extended eye closure reported by the blink guard. */
export type DwellPhase = EyeMovementState | 'ambiguous' | 'closed';

export interface DwellInput {
  now: number;
  /** Candidate key from target scoring (null = none). */
  targetId: string | null;
  phase: DwellPhase;
  confidence: number;
  /** Timestamp of the gaze sample. */
  sampleTime: number;
  /** Fixation stability 0–1 (1 = very still). */
  stability: number;
  /** Per-target multiplier (e.g. Clear requires a longer dwell). */
  dwellScale?: number;
}

export type DwellState = 'idle' | 'dwelling' | 'paused' | 'blocked' | 'cooldown' | 'locked';

export interface DwellOutput {
  targetId: string | null;
  progress: number;
  selected: string | null;
  state: DwellState;
  requiredMs: number;
  /** The current dwell would type the same key again (hold-to-repeat). */
  repeating: boolean;
}

export class AdaptiveDwellController {
  config: AdaptiveDwellConfig;
  private current: string | null = null;
  private credit = 0;
  private lastNow: number | null = null;
  private lockedId: string | null = null;
  private awaySince: number | null = null;
  private pauseSince: number | null = null;
  private cooldownUntil = 0;
  private lastRequired = 0;

  constructor(config: Partial<AdaptiveDwellConfig> = {}) {
    this.config = { ...DEFAULT_ADAPTIVE_DWELL, ...config };
  }

  setConfig(c: Partial<AdaptiveDwellConfig>) {
    this.config = { ...this.config, ...c };
  }

  getCurrent() {
    return this.current;
  }

  reset() {
    this.current = null;
    this.credit = 0;
    this.lastNow = null;
    this.lockedId = null;
    this.awaySince = null;
    this.pauseSince = null;
  }

  requiredMs(confidence: number, stability: number, scale = 1): number {
    const c = this.config;
    if (!c.adaptive) return c.dwellMs * scale;
    let base: number;
    if (confidence >= c.highConfidence && stability >= 0.6) base = c.fastMs;
    else if (confidence >= (c.highConfidence + c.minConfidence) / 2) base = c.normalMs;
    else base = c.slowMs;
    return base * scale;
  }

  private out(selected: string | null, state: DwellState): DwellOutput {
    const locked = this.current !== null && this.current === this.lockedId && !this.config.allowRepeat;
    return {
      targetId: this.current,
      progress: locked ? 0 : Math.min(this.credit, 1),
      selected,
      state: locked && state === 'idle' ? 'locked' : state,
      requiredMs: this.lastRequired,
      repeating: this.current !== null && this.current === this.lockedId && this.config.allowRepeat,
    };
  }

  private freeze(now: number, cancelAfter: number): DwellOutput {
    this.pauseSince ??= now;
    if (now - this.pauseSince >= cancelAfter) {
      this.current = null;
      this.credit = 0;
      this.awaySince = null;
    }
    return this.out(null, 'paused');
  }

  update(input: DwellInput): DwellOutput {
    const c = this.config;
    const { now } = input;
    const dt = this.lastNow === null ? 0 : Math.min(Math.max(now - this.lastNow, 0), 250);
    this.lastNow = now;

    // Tracking loss, stale samples and blinks: never advance on old data.
    const stale = now - input.sampleTime > c.staleMs;
    if (input.phase === 'closed') return this.freeze(now, 0);
    if (input.phase === 'lost' || stale) return this.freeze(now, c.lostCancelMs);
    if (input.phase === 'blink') return this.freeze(now, c.blinkHoldMs);
    if (input.confidence < c.minConfidence) {
      this.freeze(now, c.lostCancelMs * 2);
      return this.out(null, 'blocked');
    }
    this.pauseSince = null;

    // Candidate changes (ambiguous/null gets a short grace period).
    if (input.targetId !== this.current) {
      if (this.current !== null && (input.targetId === null || input.phase === 'saccade')) {
        this.awaySince ??= now;
        if (now - this.awaySince < c.leaveGraceMs) return this.out(null, 'paused');
      }
      this.current = input.targetId;
      this.credit = 0;
      this.awaySince = null;
      if (this.current !== this.lockedId) this.lockedId = null;
      return this.out(null, 'idle');
    }
    this.awaySince = null;
    if (this.current === null) return this.out(null, 'idle');

    if (now < this.cooldownUntil) return this.out(null, 'cooldown');
    const locked = this.current === this.lockedId;
    if (locked && !c.allowRepeat) return this.out(null, 'locked');

    // Only a confirmed fixation advances the dwell; micro-movements just pause it.
    if (input.phase !== 'fixation') return this.out(null, input.phase === 'saccade' ? 'idle' : 'paused');

    const required = this.requiredMs(input.confidence, input.stability, input.dwellScale ?? 1) * (locked ? c.repeatFactor : 1);
    this.lastRequired = required;
    this.credit += dt / required;
    if (this.credit >= 1) {
      const selected = this.current;
      this.lockedId = selected;
      this.credit = 0;
      this.cooldownUntil = now + c.cooldownMs;
      return this.out(selected, 'cooldown');
    }
    return this.out(null, 'dwelling');
  }
}
