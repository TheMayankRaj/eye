import { describe, expect, it } from 'vitest';
import { DEFAULT_FIXATION, FixationDetector } from '../src/tracking/fixationDetector';
import { OneEuroFilter, OneEuroFilter2D, OutlierGate } from '../src/tracking/oneEuroFilter';
import { GazeSmoother } from '../src/utils/smoothing';
import { rng } from './helpers';

function gaussian(rand: () => number) {
  return Math.sqrt(-2 * Math.log(Math.max(rand(), 1e-12))) * Math.cos(2 * Math.PI * rand());
}

/**
 * Fixation with simulated webcam gaze noise (σ = 20 px per axis, 30 fps) followed
 * by a 600 px saccade; returns jitter RMS during fixation and the lag until the
 * output is within 10% of the new position.
 */
const SIGMA = 20;
function run(filter: (p: { x: number; y: number }, t: number) => { x: number; y: number }) {
  const rand = rng(21);
  const W = 1440;
  let jitterSq = 0;
  let n = 0;
  let lagMs = Infinity;
  for (let i = 0; i < 120; i++) {
    const t = i * 33;
    const truth = i < 60 ? 400 : 1000;
    const out = filter({ x: truth + SIGMA * gaussian(rand), y: 450 + SIGMA * gaussian(rand) }, t);
    if (i >= 20 && i < 60) {
      jitterSq += (out.x - 400) ** 2 + (out.y - 450) ** 2;
      n++;
    }
    if (i >= 60 && lagMs === Infinity && Math.abs(out.x - 1000) < 0.1 * 600) lagMs = t - 60 * 33;
  }
  return { jitter: Math.sqrt(jitterSq / n), lagMs, W };
}

describe('One Euro filter vs V1 EMA', () => {
  it('reduces fixation jitter', () => {
    const f = new OneEuroFilter2D();
    const r = run((p, t) => f.filter(p, t));
    expect(r.jitter).toBeLessThan(SIGMA * Math.SQRT2 * 0.45);
  });

  it('with the default parameters, has both less jitter and less saccade lag than the V1 EMA', () => {
    const oe = new OneEuroFilter2D();
    const ema = new GazeSmoother({ smoothing: 0.7 });
    const a = run((p, t) => oe.filter(p, t));
    const b = run((p) => {
      const s = ema.next({ x: p.x / 1440, y: p.y / 900 });
      return { x: s.x * 1440, y: s.y * 900 };
    });
    expect(a.lagMs).toBeLessThan(b.lagMs);
    expect(a.jitter).toBeLessThan(b.jitter);
  });

  it('1-D filter passes a constant and resets', () => {
    const f = new OneEuroFilter();
    for (let t = 0; t < 500; t += 33) expect(f.filter(5, t)).toBeCloseTo(5, 9);
    f.reset();
    expect(f.filter(-3, 1000)).toBe(-3);
  });

  it('honours parameter changes (higher beta = less lag)', () => {
    const slow = new OneEuroFilter2D({ minCutoff: 0.5, beta: 0, dCutoff: 1 });
    const fast = new OneEuroFilter2D({ minCutoff: 0.5, beta: 0.05, dCutoff: 1 });
    slow.filter({ x: 0, y: 0 }, 0);
    fast.filter({ x: 0, y: 0 }, 0);
    expect(fast.filter({ x: 500, y: 0 }, 33).x).toBeGreaterThan(slow.filter({ x: 500, y: 0 }, 33).x);
  });
});

describe('OutlierGate', () => {
  it('drops a single-frame glitch', () => {
    const g = new OutlierGate(200);
    expect(g.push({ x: 100, y: 100 }, 0)).not.toBeNull();
    expect(g.push({ x: 900, y: 700 }, 33)).toBeNull();
    expect(g.push({ x: 105, y: 102 }, 66)).toEqual({ x: 105, y: 102 });
  });

  it('accepts a real saccade once the next sample confirms it', () => {
    const g = new OutlierGate(200);
    g.push({ x: 100, y: 100 }, 0);
    expect(g.push({ x: 900, y: 600 }, 33)).toBeNull();
    expect(g.push({ x: 905, y: 598 }, 66)).toEqual({ x: 905, y: 598 });
  });

  it('does not confirm with a stale pending sample', () => {
    const g = new OutlierGate(200, 120);
    g.push({ x: 100, y: 100 }, 0);
    g.push({ x: 900, y: 600 }, 33);
    expect(g.push({ x: 900, y: 600 }, 400)).toBeNull();
  });
});

describe('FixationDetector', () => {
  const vp = { w: 1440, h: 900 };
  const make = () => {
    const d = new FixationDetector(DEFAULT_FIXATION);
    d.setViewport(vp.w, vp.h);
    return d;
  };

  it('needs a minimum duration before declaring a fixation', () => {
    const d = make();
    const states: string[] = [];
    for (let t = 0; t <= 300; t += 33) states.push(d.update({ x: 500 + (t % 2), y: 400 }, t).state);
    expect(states[0]).toBe('unstable');
    expect(states.at(-1)).toBe('fixation');
    const firstFix = states.indexOf('fixation') * 33;
    expect(firstFix).toBeGreaterThanOrEqual(DEFAULT_FIXATION.minFixationMs);
  });

  it('detects a saccade and restarts the fixation clock', () => {
    const d = make();
    for (let t = 0; t <= 300; t += 33) d.update({ x: 300, y: 400 }, t);
    expect(d.update({ x: 1100, y: 400 }, 333).state).toBe('saccade');
    let s = d.update({ x: 1100, y: 400 }, 366);
    expect(s.state).not.toBe('fixation');
    for (let t = 399; t <= 800; t += 33) s = d.update({ x: 1100, y: 400 }, t);
    expect(s.state).toBe('fixation');
    expect(s.centroid!.x).toBeCloseTo(1100, 0);
  });

  it('treats wide dispersion as unstable, freezes on blink and resets on loss', () => {
    const d = make();
    let s = d.update({ x: 500, y: 400 }, 0);
    for (let t = 33; t <= 300; t += 33) s = d.update({ x: 500 + ((t / 33) % 2) * 90, y: 400 }, t);
    expect(s.state).not.toBe('fixation');
    expect(d.update({ x: 0, y: 0 }, 333, 'blink').state).toBe('blink');
    expect(d.update(null, 366, 'lost').state).toBe('lost');
  });
});
