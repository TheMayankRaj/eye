import { describe, expect, it } from 'vitest';
import { EmaFilter, GazeSmoother, MedianFilter2D, median, smoothingToAlpha } from '../src/utils/smoothing';

describe('median', () => {
  it('handles odd and even lengths', () => {
    expect(median([3, 1, 2])).toBe(2);
    expect(median([4, 1, 3, 2])).toBe(2.5);
    expect(median([])).toBeNaN();
  });
});

describe('EmaFilter', () => {
  it('converges toward a constant input', () => {
    const f = new EmaFilter(0.3);
    f.next(0);
    let v = 0;
    for (let i = 0; i < 40; i++) v = f.next(10);
    expect(v).toBeCloseTo(10, 3);
  });
});

describe('MedianFilter2D', () => {
  it('rejects a single-frame spike', () => {
    const f = new MedianFilter2D(5);
    [0.5, 0.5, 0.5, 0.5].forEach((x) => f.next({ x, y: x }));
    const out = f.next({ x: 0.95, y: 0.95 });
    expect(out.x).toBe(0.5);
  });
});

describe('GazeSmoother', () => {
  it('reduces jitter around a fixation', () => {
    const s = new GazeSmoother({ smoothing: 0.8 });
    const outs = [];
    for (let i = 0; i < 60; i++) outs.push(s.next({ x: 0.5 + (i % 2 ? 0.02 : -0.02), y: 0.5 }));
    const tail = outs.slice(20).map((p) => p.x);
    expect(Math.max(...tail) - Math.min(...tail)).toBeLessThan(0.02);
  });

  it('follows large saccades quickly', () => {
    const s = new GazeSmoother({ smoothing: 0.9 });
    for (let i = 0; i < 10; i++) s.next({ x: 0.1, y: 0.1 });
    let p = { x: 0, y: 0 };
    for (let i = 0; i < 8; i++) p = s.next({ x: 0.9, y: 0.9 });
    expect(p.x).toBeGreaterThan(0.7);
  });

  it('maps smoothing to a bounded alpha', () => {
    expect(smoothingToAlpha(0)).toBe(1);
    expect(smoothingToAlpha(1)).toBeGreaterThanOrEqual(0.06);
  });
});
