import { describe, expect, it } from 'vitest';
import { DwellController } from '../src/utils/dwell';

/** Simulate gaze on `id` from t0 to t1 at a given frame interval. */
function hold(c: DwellController, id: string | null, t0: number, t1: number, step = 16, paused = false) {
  const selected: string[] = [];
  let last = c.update(id, t0, paused);
  for (let t = t0 + step; t <= t1; t += step) {
    last = c.update(id, t, paused);
    if (last.selected) selected.push(last.selected);
  }
  return { selected, last };
}

describe('DwellController', () => {
  it('selects a key after the dwell duration', () => {
    const c = new DwellController({ dwellMs: 1200 });
    expect(hold(c, 'a', 0, 1100).selected).toEqual([]);
    expect(hold(c, 'a', 1116, 1300).selected).toEqual(['a']);
  });

  it('reports progress proportional to elapsed time', () => {
    const c = new DwellController({ dwellMs: 1000 });
    const { last } = hold(c, 'a', 0, 496);
    expect(last.progress).toBeCloseTo(0.5, 1);
  });

  it('uses real elapsed time, not frame counts', () => {
    const fast = new DwellController({ dwellMs: 1000 });
    const slow = new DwellController({ dwellMs: 1000 });
    expect(hold(fast, 'a', 0, 1010, 10).selected).toEqual(['a']);
    expect(hold(slow, 'a', 0, 1050, 50).selected).toEqual(['a']);
    // 30 frames is not enough when frames are 10 ms apart
    const c = new DwellController({ dwellMs: 1000 });
    expect(hold(c, 'a', 0, 300, 10).selected).toEqual([]);
  });

  it('resets when the gaze moves to another key', () => {
    const c = new DwellController({ dwellMs: 1000, leaveGraceMs: 100 });
    hold(c, 'a', 0, 800);
    hold(c, 'b', 816, 1100);
    const { last } = hold(c, 'b', 1116, 1200);
    expect(last.targetId).toBe('b');
    expect(last.progress).toBeLessThan(0.5);
  });

  it('tolerates brief jitter off the key', () => {
    const c = new DwellController({ dwellMs: 1000, leaveGraceMs: 150 });
    hold(c, 'a', 0, 600);
    hold(c, null, 616, 680); // 64 ms glitch
    const { selected } = hold(c, 'a', 696, 1150);
    expect(selected).toEqual(['a']);
  });

  it('does not repeat the same key until the gaze leaves', () => {
    const c = new DwellController({ dwellMs: 500, leaveGraceMs: 100 });
    expect(hold(c, 'a', 0, 3000).selected).toEqual(['a']);
    hold(c, null, 3016, 3300);
    expect(hold(c, 'a', 3316, 3900).selected).toEqual(['a']);
  });

  it('supports an intentional repeat mode', () => {
    const c = new DwellController({ dwellMs: 500, allowRepeat: true, repeatFactor: 1.5 });
    const { selected } = hold(c, 'a', 0, 2100);
    // 500 ms first, then every 750 ms
    expect(selected).toEqual(['a', 'a', 'a']);
  });

  it('freezes during blinks / tracking loss and resets after a long pause', () => {
    const c = new DwellController({ dwellMs: 1000, pauseResetMs: 500 });
    hold(c, 'a', 0, 600);
    const blink = hold(c, 'a', 616, 800, 16, true); // ~200 ms blink
    expect(blink.selected).toEqual([]);
    expect(blink.last.paused).toBe(true);
    expect(blink.last.progress).toBeCloseTo(0.6, 1);
    expect(hold(c, 'a', 816, 1300).selected).toEqual(['a']);

    const c2 = new DwellController({ dwellMs: 1000, pauseResetMs: 500 });
    hold(c2, 'a', 0, 600);
    hold(c2, 'a', 616, 1400, 16, true); // face lost for ~800 ms
    const after = hold(c2, 'a', 1416, 1800);
    expect(after.selected).toEqual([]);
    expect(after.last.progress).toBeLessThan(0.5);
  });

  it('ignores huge gaps such as a background tab', () => {
    const c = new DwellController({ dwellMs: 1000 });
    c.update('a', 0);
    const r = c.update('a', 10_000);
    expect(r.selected).toBeNull();
  });
});
