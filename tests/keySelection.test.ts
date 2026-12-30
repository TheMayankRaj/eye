import { describe, expect, it } from 'vitest';
import { AdaptiveDwellController, DEFAULT_ADAPTIVE_DWELL, type DwellInput } from '../src/keyboard/adaptiveDwell';
import { chooseTarget, DEFAULT_SCORING, type TargetRect } from '../src/keyboard/keyTargetScoring';

const keys: TargetRect[] = ['q', 'w', 'e'].map((id, i) => ({ id, left: i * 100, top: 0, width: 90, height: 90 }));
const at = (x: number, y = 45, n = 6) => ({ point: { x, y }, recent: Array.from({ length: n }, () => ({ x, y })) });

describe('chooseTarget', () => {
  it('picks the key under a stable fixation', () => {
    const r = chooseTarget(keys, { ...at(145), confidence: 0.9, previousId: null });
    expect(r.candidateId).toBe('w');
    expect(r.ambiguous).toBe(false);
  });

  it('is ambiguous on the boundary between two keys', () => {
    const r = chooseTarget(keys, { point: { x: 95, y: 45 }, recent: [{ x: 85, y: 45 }, { x: 105, y: 45 }, { x: 88, y: 45 }, { x: 102, y: 45 }], confidence: 0.9, previousId: null });
    expect(r.candidateId).toBeNull();
    expect(r.ambiguous).toBe(true);
  });

  it('hysteresis keeps the current key when gaze drifts slightly over the edge', () => {
    const r = chooseTarget(keys, { point: { x: 96, y: 45 }, recent: [{ x: 92, y: 45 }, { x: 96, y: 45 }, { x: 88, y: 45 }], confidence: 0.9, previousId: 'q' });
    expect(r.candidateId).toBe('q');
  });

  it('snaps the interaction point only with high confidence, and never changes the raw point', () => {
    const hi = chooseTarget(keys, { ...at(130), confidence: 0.9, previousId: null });
    const lo = chooseTarget(keys, { ...at(130), confidence: 0.5, previousId: null });
    const off = chooseTarget(keys, { ...at(130), confidence: 0.9, previousId: null }, { ...DEFAULT_SCORING, snapping: false });
    expect(hi.interactionPoint).toEqual({ x: 145, y: 45 });
    expect(lo.interactionPoint).toEqual({ x: 130, y: 45 });
    expect(off.interactionPoint).toEqual({ x: 130, y: 45 });
  });

  it('returns nothing far from every key', () => {
    expect(chooseTarget(keys, { ...at(900, 600), confidence: 0.9, previousId: null }).candidateId).toBeNull();
    expect(chooseTarget([], { ...at(0), confidence: 1, previousId: null }).candidateId).toBeNull();
  });
});

describe('AdaptiveDwellController', () => {
  const input = (now: number, extra: Partial<DwellInput> = {}): DwellInput => ({
    now,
    targetId: 'a',
    phase: 'fixation',
    confidence: 0.9,
    sampleTime: now,
    stability: 0.9,
    ...extra,
  });
  const runUntilSelect = (c: AdaptiveDwellController, extra: Partial<DwellInput> = {}, from = 0, limit = 5000) => {
    for (let t = from; t <= from + limit; t += 16) {
      const o = c.update(input(t, extra));
      if (o.selected) return t - from;
    }
    return null;
  };

  it('chooses dwell time by confidence and stability', () => {
    const c = new AdaptiveDwellController();
    expect(c.requiredMs(0.9, 0.9)).toBe(DEFAULT_ADAPTIVE_DWELL.fastMs);
    expect(c.requiredMs(0.7, 0.3)).toBe(DEFAULT_ADAPTIVE_DWELL.normalMs);
    expect(c.requiredMs(0.5, 0.9)).toBe(DEFAULT_ADAPTIVE_DWELL.slowMs);
    expect(c.requiredMs(0.9, 0.9, 1.6)).toBeCloseTo(DEFAULT_ADAPTIVE_DWELL.fastMs * 1.6);
    expect(new AdaptiveDwellController({ adaptive: false, dwellMs: 1200 }).requiredMs(0.99, 1)).toBe(1200);
  });

  it('selects after the stable dwell time (650–900 ms band)', () => {
    const ms = runUntilSelect(new AdaptiveDwellController())!;
    expect(ms).toBeGreaterThanOrEqual(650);
    expect(ms).toBeLessThanOrEqual(950);
  });

  it('takes longer for low-confidence gaze and for Clear (dwellScale)', () => {
    const slow = runUntilSelect(new AdaptiveDwellController(), { confidence: 0.55 })!;
    const clear = runUntilSelect(new AdaptiveDwellController(), { dwellScale: 1.6 })!;
    expect(slow).toBeGreaterThanOrEqual(1300);
    expect(slow).toBeLessThanOrEqual(1850);
    expect(clear).toBeGreaterThan(DEFAULT_ADAPTIVE_DWELL.fastMs * 1.5);
  });

  it('blocks selection below the minimum confidence', () => {
    const c = new AdaptiveDwellController();
    expect(runUntilSelect(c, { confidence: 0.3 }, 0, 3000)).toBeNull();
    expect(c.update(input(3100, { confidence: 0.3 })).state).toBe('blocked');
  });

  it('never advances on stale samples', () => {
    const c = new AdaptiveDwellController();
    c.update(input(0));
    let o = c.update(input(16));
    for (let t = 32; t < 2000; t += 16) o = c.update({ ...input(t), sampleTime: 0 });
    expect(o.selected).toBeNull();
    expect(o.progress).toBe(0);
  });

  it('only a confirmed fixation advances dwell; saccades and micro-movement do not', () => {
    const c = new AdaptiveDwellController();
    expect(runUntilSelect(c, { phase: 'unstable' }, 0, 2000)).toBeNull();
    expect(runUntilSelect(new AdaptiveDwellController(), { phase: 'saccade' }, 0, 2000)).toBeNull();
  });

  it('freezes progress during a short blink and cancels after a long one', () => {
    const c = new AdaptiveDwellController();
    let t = 0;
    for (; t < 400; t += 16) c.update(input(t));
    const before = c.update(input(t)).progress;
    let o = c.update(input(t + 16, { phase: 'blink' }));
    o = c.update(input(t + 200, { phase: 'blink' }));
    expect(o.progress).toBeCloseTo(before, 5);
    o = c.update(input(t + 216));
    expect(o.progress).toBeGreaterThanOrEqual(before);
    o = c.update(input(t + 300, { phase: 'blink' }));
    o = c.update(input(t + 300 + DEFAULT_ADAPTIVE_DWELL.blinkHoldMs + 10, { phase: 'blink' }));
    expect(o.targetId).toBeNull();
  });

  it('applies a cooldown and locks the key against accidental repeats (repeat disabled)', () => {
    const c = new AdaptiveDwellController({ allowRepeat: false });
    const first = runUntilSelect(c)!;
    expect(c.update(input(first + 16)).state).toBe('cooldown');
    expect(runUntilSelect(c, {}, first + 400, 4000)).toBeNull();
  });

  it('cancels immediately on an extended eye closure and never selects while closed', () => {
    const c = new AdaptiveDwellController();
    let t = 0;
    for (; t < 400; t += 16) c.update(input(t));
    let o = c.update(input(t, { phase: 'closed' }));
    expect(o.targetId).toBeNull();
    expect(o.progress).toBe(0);
    for (t += 16; t < 3000; t += 16) {
      o = c.update(input(t, { phase: 'closed' }));
      expect(o.selected).toBeNull();
    }
  });

  it('repeats letters by default with a longer dwell (HELLO, BOOK, COFFEE)', () => {
    const c = new AdaptiveDwellController();
    const first = runUntilSelect(c)!;
    const second = runUntilSelect(c, {}, first + 16)!;
    expect(second).toBeGreaterThan(first * 1.3);
  });

  it('allows deliberate repeats with a longer dwell when enabled', () => {
    const c = new AdaptiveDwellController({ allowRepeat: true });
    const first = runUntilSelect(c)!;
    const second = runUntilSelect(c, {}, first + 16)!;
    expect(second).toBeGreaterThan(first * 1.3);
  });

  it('moving to another key restarts dwell after a short grace period', () => {
    const c = new AdaptiveDwellController();
    for (let t = 0; t < 400; t += 16) c.update(input(t));
    const o = c.update(input(416, { targetId: 'b' }));
    expect(o.targetId).toBe('b');
    expect(o.progress).toBe(0);
  });
});
