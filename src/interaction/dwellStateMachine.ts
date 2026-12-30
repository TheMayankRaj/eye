/**
 * V4 deterministic dwell-selection state machine.
 *
 *   IDLE ─► TARGET_ACQUISITION ─(stable ≥ acquireMs)─► FIXATION ─► DWELLING ─(credit ≥ 1, re-verified)─► COMMITTED ─► COOLDOWN ─► IDLE
 *                 ▲                                                      │
 *                 └──────── different target (immediate, credit reset) ◄─┘
 *   any ─(blink)─► BLINK_PAUSED ─(2 good frames on the SAME target)─► previous state
 *                        └─(blink longer than the grace window, or another target)─► cancel
 *   any ─(stale frame / tracking loss)─► TRACKING_LOST ─(> lostCancelMs)─► cancel
 *   any ─(confidence < min)─► LOW_CONFIDENCE (frozen; cancelled if it persists)
 *
 * Invariants (tested):
 *   - exactly one target at a time; highlighted = dwell target = committed target;
 *   - dwell credit only accumulates on fresh samples, in a confirmed fixation,
 *     with sufficient classifier evidence (`advance`);
 *   - a commit is re-verified on the committing frame (same target, fresh, advance);
 *   - blink time never counts; blinks never commit;
 *   - after a commit the key is locked until the gaze leaves it for rearmMs
 *     (explicit re-activation for repeated letters — no hold-to-repeat).
 */

export type DwellMachineState =
  | 'IDLE'
  | 'TARGET_ACQUISITION'
  | 'FIXATION'
  | 'DWELLING'
  | 'BLINK_PAUSED'
  | 'COMMITTED'
  | 'COOLDOWN'
  | 'TRACKING_LOST'
  | 'LOW_CONFIDENCE';

export interface DwellMachineConfig {
  adaptive: boolean;
  dwellMs: number;
  fastMs: number;
  normalMs: number;
  slowMs: number;
  minConfidence: number;
  highConfidence: number;
  /** Stable target time before dwell starts. */
  acquireMs: number;
  cooldownMs: number;
  /** Blinks longer than this cancel the dwell. */
  blinkGraceMs: number;
  /** Good frames on the same target required after a blink before dwell resumes. */
  reacquireFrames: number;
  lostCancelMs: number;
  /** Samples older than this are stale and never advance dwell. */
  staleMs: number;
  /** No candidate (gaze between keys) for longer than this cancels the dwell. */
  leaveCancelMs: number;
  /** A committed key re-arms after the gaze has left it for this long. */
  rearmMs: number;
  /**
   * Count 'unstable' (between fixation and saccade) frames as valid dwell time
   * when the classifier evidence is decisive. Saccades never count.
   */
  unstableCounts: boolean;
}

export const DEFAULT_DWELL_MACHINE: DwellMachineConfig = {
  adaptive: true,
  dwellMs: 900,
  fastMs: 800,
  normalMs: 950,
  slowMs: 1300,
  minConfidence: 0.45,
  highConfidence: 0.8,
  acquireMs: 120,
  cooldownMs: 350,
  blinkGraceMs: 300,
  reacquireFrames: 2,
  lostCancelMs: 250,
  staleMs: 150,
  leaveCancelMs: 150,
  rearmMs: 150,
  // Tuned on a separate synthetic subject/seed set (tests/_sweep was the study):
  // counting decisive 'unstable' frames cut time per letter without adding errors.
  unstableCounts: true,
};

export type GazePhase = 'fixation' | 'saccade' | 'unstable' | 'blink' | 'closed' | 'lost';

export interface DwellMachineInput {
  now: number;
  /** Capture time of the gaze sample this decision is based on. */
  sampleTime: number;
  /** Classifier candidate (null = none / ambiguous). */
  targetId: string | null;
  /** Classifier evidence sufficient to accumulate dwell on targetId. */
  advance: boolean;
  phase: GazePhase;
  confidence: number;
  stability: number;
  dwellScale?: number;
}

export interface DwellMachineOutput {
  state: DwellMachineState;
  /** Target shown as highlighted (always the dwell target). */
  targetId: string | null;
  progress: number;
  /** Committed this frame (always equals targetId of this frame). */
  selected: string | null;
  requiredMs: number;
  /** The highlighted key was just typed and is waiting to be re-armed. */
  locked: boolean;
}

export class DwellStateMachine {
  config: DwellMachineConfig;
  state: DwellMachineState = 'IDLE';
  private target: string | null = null;
  private credit = 0;
  private acquireT = 0;
  private lastNow: number | null = null;
  private resumeState: DwellMachineState = 'IDLE';
  private pauseSince: number | null = null;
  private goodFrames = 0;
  private noneSince: number | null = null;
  private lockedId: string | null = null;
  private awayFromLockedSince: number | null = null;
  private cooldownUntil = 0;
  private required = 0;

  constructor(config: Partial<DwellMachineConfig> = {}) {
    this.config = { ...DEFAULT_DWELL_MACHINE, ...config };
  }

  setConfig(c: Partial<DwellMachineConfig>) {
    this.config = { ...this.config, ...c };
  }

  get currentTarget() {
    return this.target;
  }

  reset() {
    this.state = 'IDLE';
    this.target = null;
    this.credit = 0;
    this.acquireT = 0;
    this.lastNow = null;
    this.pauseSince = null;
    this.goodFrames = 0;
    this.noneSince = null;
    this.lockedId = null;
    this.awayFromLockedSince = null;
  }

  requiredMs(confidence: number, stability: number, scale = 1): number {
    const c = this.config;
    if (!c.adaptive) return c.dwellMs * scale;
    const base = confidence >= c.highConfidence && stability >= 0.6 ? c.fastMs : confidence >= (c.highConfidence + c.minConfidence) / 2 ? c.normalMs : c.slowMs;
    return base * scale;
  }

  private cancel(state: DwellMachineState = 'IDLE') {
    this.target = null;
    this.credit = 0;
    this.acquireT = 0;
    this.goodFrames = 0;
    this.pauseSince = null;
    this.state = state;
  }

  private out(selected: string | null = null): DwellMachineOutput {
    return {
      state: this.state,
      targetId: this.target,
      progress: this.state === 'DWELLING' || this.state === 'BLINK_PAUSED' || this.state === 'TRACKING_LOST' || this.state === 'LOW_CONFIDENCE' ? Math.min(this.credit, 1) : 0,
      selected,
      requiredMs: this.required,
      locked: this.target !== null && this.target === this.lockedId,
    };
  }

  /** Enter a paused state, remembering where to resume. */
  private pause(state: DwellMachineState, now: number) {
    if (this.state !== 'BLINK_PAUSED' && this.state !== 'TRACKING_LOST' && this.state !== 'LOW_CONFIDENCE') this.resumeState = this.state;
    if (this.state !== state) this.pauseSince = now;
    this.pauseSince ??= now;
    this.state = state;
    this.goodFrames = 0;
  }

  update(input: DwellMachineInput): DwellMachineOutput {
    const c = this.config;
    const now = input.now;
    const dt = this.lastNow === null ? 0 : Math.min(Math.max(now - this.lastNow, 0), 100);
    this.lastNow = now;

    // Re-arm a committed key once the gaze has clearly left it. Blink, closed and
    // lost frames freeze this timer: they are neither "looking away" (a blink must
    // never re-arm a key) nor "looking back" (a blink during a look-away still counts).
    const interrupted = input.phase === 'blink' || input.phase === 'closed' || input.phase === 'lost';
    if (this.lockedId !== null && !interrupted) {
      if (input.targetId !== this.lockedId) {
        this.awayFromLockedSince ??= now;
        if (now - this.awayFromLockedSince >= c.rearmMs) {
          this.lockedId = null;
          this.awayFromLockedSince = null;
        }
      } else this.awayFromLockedSince = null;
    }

    // ---- Interruptions: never act on old or eyes-closed data ----
    const stale = now - input.sampleTime > c.staleMs;
    if (input.phase === 'closed') {
      this.cancel('TRACKING_LOST');
      return this.out();
    }
    if (input.phase === 'blink') {
      this.pause('BLINK_PAUSED', now);
      if (now - (this.pauseSince ?? now) > c.blinkGraceMs) this.cancel('BLINK_PAUSED');
      return this.out();
    }
    if (stale || input.phase === 'lost') {
      this.pause('TRACKING_LOST', now);
      if (now - (this.pauseSince ?? now) > c.lostCancelMs) this.cancel('TRACKING_LOST');
      return this.out();
    }
    if (input.confidence < c.minConfidence) {
      this.pause('LOW_CONFIDENCE', now);
      if (now - (this.pauseSince ?? now) > c.lostCancelMs * 2) this.cancel('LOW_CONFIDENCE');
      return this.out();
    }

    // ---- Returning from a pause: verify the same target on consecutive good frames ----
    if (this.state === 'BLINK_PAUSED' || this.state === 'TRACKING_LOST' || this.state === 'LOW_CONFIDENCE') {
      if (this.target === null) {
        this.state = 'IDLE';
      } else if (input.targetId === this.target) {
        this.goodFrames++;
        if (this.goodFrames < c.reacquireFrames) return this.out();
        this.state = this.resumeState === 'COMMITTED' || this.resumeState === 'COOLDOWN' ? 'IDLE' : this.resumeState;
        this.pauseSince = null;
      } else if (input.targetId !== null) {
        this.cancel('IDLE'); // looked at a different key during the blink: start over below
      } else {
        this.goodFrames = 0;
        if (now - (this.pauseSince ?? now) > c.leaveCancelMs + c.blinkGraceMs) this.cancel('IDLE');
        return this.out();
      }
    }

    if (this.state === 'COMMITTED') this.state = 'COOLDOWN';
    if (this.state === 'COOLDOWN') {
      if (now < this.cooldownUntil) return this.out();
      this.state = 'IDLE';
      this.target = null;
    }

    // ---- Target identity ----
    const cand = input.targetId;
    if (cand === null) {
      if (this.target !== null) {
        this.noneSince ??= now;
        if (now - this.noneSince > c.leaveCancelMs) this.cancel('IDLE');
      }
      return this.out();
    }
    this.noneSince = null;
    if (cand !== this.target) {
      // Intentional change of target: the previous dwell is discarded at once.
      this.cancel('TARGET_ACQUISITION');
      this.target = cand;
    }
    if (this.target === this.lockedId) {
      // Just typed: wait for an explicit re-activation (look away, then back).
      this.state = 'IDLE';
      this.credit = 0;
      this.acquireT = 0;
      return this.out();
    }
    if (this.state === 'IDLE') this.state = 'TARGET_ACQUISITION';

    const valid = input.advance && (input.phase === 'fixation' || (c.unstableCounts && input.phase === 'unstable'));

    if (this.state === 'TARGET_ACQUISITION') {
      if (valid) this.acquireT += dt;
      if (this.acquireT >= c.acquireMs) this.state = 'FIXATION';
      return this.out();
    }
    if (this.state === 'FIXATION') this.state = 'DWELLING';

    // DWELLING
    this.required = this.requiredMs(input.confidence, input.stability, input.dwellScale ?? 1);
    if (!valid) return this.out(); // held: transition zone, micro-saccade or unstable gaze
    this.credit += dt / this.required;
    if (this.credit < 1) return this.out();

    // Re-verify immediately before committing.
    if (input.targetId !== this.target || !input.advance || stale) return this.out();
    const selected = this.target;
    this.state = 'COMMITTED';
    this.lockedId = selected;
    this.awayFromLockedSince = null;
    this.cooldownUntil = now + c.cooldownMs;
    const o = this.out(selected);
    this.credit = 0;
    return { ...o, progress: 1 };
  }
}
