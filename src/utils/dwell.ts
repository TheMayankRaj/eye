/**
 * Dwell-time selection controller (framework independent).
 *
 * Feed it the id of the target currently under the gaze point once per frame
 * together with a timestamp. It accumulates *real elapsed time* (not frames),
 * tolerates brief jitter off a key, freezes during blinks / tracking loss,
 * and refuses to re-select the same key until the gaze has left it.
 */

export interface DwellConfig {
  /** Time the gaze must rest on a target to select it. */
  dwellMs: number;
  /** Brief exits shorter than this keep the dwell progress (absorbs jitter). */
  leaveGraceMs: number;
  /** If tracking stays paused longer than this, progress resets. */
  pauseResetMs: number;
  /** Allow repeated selection by keeping the gaze on a key (slower than first selection). */
  allowRepeat: boolean;
  /** Multiplier on dwellMs before a held key repeats. */
  repeatFactor: number;
  /** Ignore gaps between updates larger than this (e.g. a background tab). */
  maxFrameGapMs: number;
}

export const DEFAULT_DWELL: DwellConfig = {
  dwellMs: 1200,
  leaveGraceMs: 160,
  pauseResetMs: 700,
  allowRepeat: false,
  repeatFactor: 1.5,
  maxFrameGapMs: 500,
};

export const DWELL_MIN_MS = 500;
export const DWELL_MAX_MS = 3000;

export interface DwellUpdate {
  /** Target currently being dwelt on (highlighted). */
  targetId: string | null;
  /** 0–1 progress toward selection. */
  progress: number;
  /** Id selected on this update, if any. */
  selected: string | null;
  paused: boolean;
  /** True when the focused target was just selected and is waiting for the gaze to leave. */
  locked: boolean;
}

export class DwellController {
  private config: DwellConfig;
  private current: string | null = null;
  private elapsed = 0;
  private lastTime: number | null = null;
  private lockedId: string | null = null;
  private awaySince: number | null = null;
  private pausedSince: number | null = null;

  constructor(config: Partial<DwellConfig> = {}) {
    this.config = { ...DEFAULT_DWELL, ...config };
  }

  setConfig(config: Partial<DwellConfig>) {
    this.config = { ...this.config, ...config };
  }

  getCurrent(): string | null {
    return this.current;
  }

  getConfig(): DwellConfig {
    return { ...this.config };
  }

  reset() {
    this.current = null;
    this.elapsed = 0;
    this.lastTime = null;
    this.lockedId = null;
    this.awaySince = null;
    this.pausedSince = null;
  }

  private required(): number {
    return this.current !== null && this.current === this.lockedId
      ? this.config.dwellMs * this.config.repeatFactor
      : this.config.dwellMs;
  }

  private snapshot(selected: string | null, paused: boolean): DwellUpdate {
    const locked = this.current !== null && this.current === this.lockedId;
    const progress = locked && !this.config.allowRepeat ? 0 : Math.min(this.elapsed / this.required(), 1);
    return { targetId: this.current, progress, selected, paused, locked };
  }

  update(targetId: string | null, now: number, paused = false): DwellUpdate {
    const rawDt = this.lastTime === null ? 0 : now - this.lastTime;
    const dt = rawDt < 0 || rawDt > this.config.maxFrameGapMs ? 0 : rawDt;
    this.lastTime = now;

    if (paused) {
      if (this.pausedSince === null) this.pausedSince = now;
      if (now - this.pausedSince >= this.config.pauseResetMs) {
        this.current = null;
        this.elapsed = 0;
        this.awaySince = null;
      }
      return this.snapshot(null, true);
    }
    this.pausedSince = null;

    if (targetId !== this.current) {
      // Entering a target from nothing switches immediately; leaving or
      // switching between targets waits out a short grace period.
      if (this.current !== null) {
        if (this.awaySince === null) this.awaySince = now;
        if (now - this.awaySince < this.config.leaveGraceMs) {
          return this.snapshot(null, false);
        }
      }
      this.current = targetId;
      this.elapsed = 0;
      this.awaySince = null;
      if (this.current !== this.lockedId) this.lockedId = null;
      return this.snapshot(null, false);
    }

    this.awaySince = null;
    if (this.current === null) return this.snapshot(null, false);

    const locked = this.current === this.lockedId;
    if (locked && !this.config.allowRepeat) return this.snapshot(null, false);

    this.elapsed += dt;
    if (this.elapsed >= this.required()) {
      const selected = this.current;
      this.lockedId = selected;
      this.elapsed = 0;
      return this.snapshot(selected, false);
    }
    return this.snapshot(null, false);
  }
}
