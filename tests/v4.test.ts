import { describe, expect, it } from 'vitest';
import { classifyTarget, DEFAULT_CLASSIFIER, rectProbability, zoneOf } from '../src/interaction/targetClassifier';
import { DwellStateMachine, type DwellMachineInput } from '../src/interaction/dwellStateMachine';
import { SelectionEngine, staticTargets } from '../src/interaction/selectionEngine';
import type { TargetRect } from '../src/keyboard/keyTargetScoring';
import { DEFAULT_FIXATION } from '../src/tracking/fixationDetector';
import { DEFAULT_ZOOM } from '../src/keyboard/keyboardZoom';
import { chooseRegional, keyboardVerdict, keyCenter, planKeyboardCalibration, refinementKeys, validateKey, type KeyRectN } from '../src/calibration/keyboardCalibration';
import { canvasBackingSize, mirrorX, normToViewport, rectContains, viewportToNorm, withinRect } from '../src/utils/coordinates';
import { predictCalibrated } from '../src/calibration/calibrationRunner';
import { rng } from './helpers';
import { NEUTRAL_HEAD, simulateCalibration, simulateFeatures, type SimSubject } from './synthetic';
import { keyboardKeysN, keyboardRects, simulateTyping } from './typingSim';

const subject: SimSubject = { base: NEUTRAL_HEAD, opts: { noisePx: 0.25, irisNoisePx: 0.35, kappaLeft: [1, 0.5], kappaRight: [-1, 0.5], lidDrag: 0.4 } };

// Two adjacent 100×80 keys with an 8 px gap: A [0,100] and B [108,208].
const A: TargetRect = { id: 'A', left: 0, top: 0, width: 100, height: 80 };
const B: TargetRect = { id: 'B', left: 108, top: 0, width: 100, height: 80 };
const C: TargetRect = { id: 'C', left: 0, top: 88, width: 100, height: 80 };
const KEYS = [A, B, C];
const around = (x: number, y: number, n = 6, jitter = 2) => Array.from({ length: n }, (_, i) => ({ x: x + ((i % 3) - 1) * jitter, y: y + ((i % 2) * 2 - 1) * jitter }));

describe('V4 target classifier', () => {
  it('advances on a key only when the fixation is inside its safe central zone', () => {
    const r = classifyTarget(KEYS, { point: { x: 50, y: 40 }, recent: around(50, 40), previousId: null });
    expect(r.candidateId).toBe('A');
    expect(r.advance).toBe(true);
    expect(r.zone).toBe('safe');
  });

  it('never picks the nearest key for gaze between two keys', () => {
    for (const x of [98, 104, 110]) {
      const r = classifyTarget(KEYS, { point: { x, y: 40 }, recent: around(x, 40), previousId: null });
      expect(r.advance).toBe(false);
      expect(r.candidateId).toBeNull();
    }
  });

  it('holds the current candidate in the transition zone without advancing', () => {
    const r = classifyTarget(KEYS, { point: { x: 93, y: 40 }, recent: around(93, 40), previousId: 'A' });
    expect(r.candidateId).toBe('A');
    expect(r.advance).toBe(false);
    expect(r.zone).toBe('transition');
  });

  it('does not start a new key in its transition zone, but switches once its safe zone is reached', () => {
    const edge = classifyTarget(KEYS, { point: { x: 113, y: 40 }, recent: around(113, 40), previousId: 'A' });
    expect(edge.advance).toBe(false);
    expect(edge.candidateId).not.toBe('B');
    const inside = classifyTarget(KEYS, { point: { x: 158, y: 40 }, recent: around(158, 40), previousId: 'A' });
    expect(inside.candidateId).toBe('B');
    expect(inside.advance).toBe(true);
  });

  it('holds (never advances) a candidate whose centroid jitters just past an outer edge', () => {
    const r = classifyTarget(KEYS, { point: { x: 50, y: -4 }, recent: around(50, -4), previousId: 'A' });
    expect(r.candidateId).toBe('A');
    expect(r.advance).toBe(false);
    const fresh = classifyTarget(KEYS, { point: { x: 50, y: -4 }, recent: around(50, -4), previousId: null });
    expect(fresh.candidateId).toBeNull();
  });

  it('withholds evidence when the fixation is too scattered', () => {
    const scattered = [-30, 130, 20, 90, -10, 120].map((x, i) => ({ x, y: 40 + (i % 2 ? 30 : -30) }));
    const r = classifyTarget(KEYS, { point: { x: 50, y: 40 }, recent: scattered, previousId: null });
    expect(r.advance).toBe(false);
  });

  it('withholds evidence before the minimum number of samples', () => {
    const r = classifyTarget(KEYS, { point: { x: 50, y: 40 }, recent: around(50, 40, 2), previousId: null });
    expect(r.advance).toBe(false);
  });

  it('only snaps the cursor when evidence is sufficient', () => {
    const ok = classifyTarget(KEYS, { point: { x: 40, y: 35 }, recent: around(40, 35), previousId: null });
    expect(ok.snapped).toBe(true);
    expect(ok.interactionPoint).toEqual({ x: 50, y: 40 });
    const gap = classifyTarget(KEYS, { point: { x: 104, y: 40 }, recent: around(104, 40), previousId: null });
    expect(gap.snapped).toBe(false);
    expect(gap.interactionPoint.x).toBeCloseTo(104, 0);
  });

  it('Gaussian rectangle probabilities are consistent', () => {
    expect(rectProbability(A, { x: 50, y: 40 }, 1)).toBeCloseTo(1, 5);
    expect(rectProbability(A, { x: 100, y: 40 }, 10)).toBeCloseTo(0.5, 2);
    expect(zoneOf(A, { x: 50, y: 40 }, 0.75)).toBe('safe');
    expect(zoneOf(A, { x: 95, y: 40 }, 0.75)).toBe('transition');
    expect(zoneOf(A, { x: 101, y: 40 }, 0.75)).toBe('outside');
  });

  it('vertical neighbours are separated as strictly as horizontal ones', () => {
    const r = classifyTarget(KEYS, { point: { x: 50, y: 84 }, recent: around(50, 84), previousId: null });
    expect(r.advance).toBe(false);
    expect(DEFAULT_CLASSIFIER.safeZone).toBeLessThan(1);
  });
});

// ---- Dwell state machine ----
const FRAME = 1000 / 30;
function drive(m: DwellStateMachine, frames: Array<Partial<DwellMachineInput>>, start = 0) {
  const outs = [];
  let t = start;
  for (const f of frames) {
    const o = m.update({ now: t, sampleTime: t, targetId: 'A', advance: true, phase: 'fixation', confidence: 1, stability: 1, ...f });
    outs.push({ t, ...o });
    // Invariant: a commit is always the highlighted target of the same frame.
    if (o.selected) expect(o.selected).toBe(o.targetId);
    t += FRAME;
  }
  return { outs, t };
}
const repeat = (n: number, f: Partial<DwellMachineInput> = {}) => Array.from({ length: n }, () => f);
const commits = (outs: Array<{ selected: string | null }>) => outs.filter((o) => o.selected).map((o) => o.selected);

describe('V4 dwell state machine', () => {
  it('passes through the explicit states and commits once after acquire + dwell', () => {
    const m = new DwellStateMachine();
    const { outs } = drive(m, repeat(45));
    const seen = new Set(outs.map((o) => o.state));
    for (const s of ['TARGET_ACQUISITION', 'DWELLING', 'COMMITTED', 'COOLDOWN']) expect(seen.has(s as never)).toBe(true);
    const at = outs.find((o) => o.selected)!.t;
    expect(at).toBeGreaterThanOrEqual(800 + 100);
    expect(at).toBeLessThanOrEqual(1000 + 150 + FRAME);
    expect(commits(outs)).toEqual(['A']);
  });

  it('never repeats a key while the gaze stays on it; re-arms after an explicit look-away', () => {
    const m = new DwellStateMachine();
    const hold = drive(m, repeat(150)); // 5 s on A
    expect(commits(hold.outs)).toEqual(['A']);
    const away = drive(m, repeat(8, { targetId: null, advance: false }), hold.t); // ~260 ms off the key
    const back = drive(m, repeat(45), away.t);
    expect(commits(back.outs)).toEqual(['A']);
  });

  it('a blink while looking at a typed key never re-arms it; a blink during a look-away does not void it', () => {
    const m = new DwellStateMachine();
    const hold = drive(m, repeat(40));
    const blink = drive(m, repeat(9, { phase: 'blink', advance: false }), hold.t); // 300 ms blink on the typed key
    const back = drive(m, repeat(90), blink.t);
    expect(commits([...hold.outs, ...blink.outs, ...back.outs])).toEqual(['A']);
    const away1 = drive(m, repeat(3, { targetId: null, advance: false }), back.t);
    const b2 = drive(m, repeat(6, { phase: 'blink', advance: false, targetId: null }), away1.t);
    const away2 = drive(m, repeat(3, { targetId: null, advance: false }), b2.t);
    const again = drive(m, repeat(45), away2.t);
    expect(commits(again.outs)).toEqual(['A']);
  });

  it('a brief flicker off the key does not count as re-activation', () => {
    const m = new DwellStateMachine();
    const hold = drive(m, repeat(40));
    const flick = drive(m, repeat(2, { targetId: 'B', advance: false }), hold.t);
    const back = drive(m, repeat(90), flick.t);
    expect(commits([...hold.outs, ...flick.outs, ...back.outs])).toEqual(['A']);
  });

  it('cancels at once on a target change and commits the new target only after a full dwell', () => {
    const m = new DwellStateMachine();
    const a = drive(m, repeat(24)); // ~800 ms on A: not yet committed
    expect(commits(a.outs)).toEqual([]);
    expect(a.outs.at(-1)!.progress).toBeGreaterThan(0.5);
    const b = drive(m, repeat(40, { targetId: 'B' }), a.t);
    expect(b.outs[0].progress).toBe(0);
    expect(b.outs[0].targetId).toBe('B');
    const firstB = b.outs.findIndex((o) => o.selected);
    expect(commits(b.outs)).toEqual(['B']);
    expect(firstB * FRAME).toBeGreaterThanOrEqual(800 + 100);
  });

  it('holds (no progress, no cancel) while evidence is insufficient', () => {
    const m = new DwellStateMachine();
    const a = drive(m, repeat(15));
    const p = a.outs.at(-1)!.progress;
    const held = drive(m, repeat(30, { advance: false }), a.t);
    expect(held.outs.every((o) => o.targetId === 'A' && Math.abs(o.progress - p) < 1e-9 && !o.selected)).toBe(true);
  });

  it('cancels when the gaze leaves every key for longer than leaveCancelMs', () => {
    const m = new DwellStateMachine();
    const a = drive(m, repeat(15));
    const gone = drive(m, repeat(8, { targetId: null, advance: false }), a.t);
    expect(gone.outs.at(-1)!.targetId).toBeNull();
    expect(gone.outs.at(-1)!.progress).toBe(0);
  });

  it('rejects stale frames: no progress, and a commit never happens on old data', () => {
    const m = new DwellStateMachine();
    const a = drive(m, repeat(20));
    const p = a.outs.at(-1)!.progress;
    // Frames whose sample is 400 ms old (pipeline stalled; the UI keeps ticking).
    const outs = [];
    let t = a.t;
    for (let i = 0; i < 60; i++) {
      outs.push(m.update({ now: t, sampleTime: a.t - 400, targetId: 'A', advance: true, phase: 'fixation', confidence: 1, stability: 1 }));
      t += FRAME;
    }
    expect(outs.some((o) => o.selected)).toBe(false);
    expect(outs[0].progress).toBeLessThanOrEqual(p + 1e-9);
    expect(outs.at(-1)!.state).toBe('TRACKING_LOST');
  });

  it('a short blink freezes progress, never counts, never commits, and resumes on the same key', () => {
    const m = new DwellStateMachine();
    const a = drive(m, repeat(20));
    const p = a.outs.at(-1)!.progress;
    const blink = drive(m, repeat(6, { phase: 'blink', advance: false }), a.t); // 200 ms
    expect(blink.outs.every((o) => o.state === 'BLINK_PAUSED' && !o.selected && Math.abs(o.progress - p) < 1e-9 && o.targetId === 'A')).toBe(true);
    const after = drive(m, repeat(40), blink.t);
    // two reacquire frames without progress
    expect(after.outs[0].progress).toBeCloseTo(p, 9);
    expect(commits(after.outs)).toEqual(['A']);
    // blink time not counted: the commit comes at least the remaining dwell after the blink
    const idx = after.outs.findIndex((o) => o.selected);
    expect(idx * FRAME).toBeGreaterThanOrEqual((1 - p) * 800 - FRAME);
  });

  it('a blink followed by a different key cancels the old dwell', () => {
    const m = new DwellStateMachine();
    const a = drive(m, repeat(25));
    const blink = drive(m, repeat(5, { phase: 'blink', advance: false }), a.t);
    const b = drive(m, repeat(3, { targetId: 'B' }), blink.t);
    expect(b.outs[0].targetId).toBe('B');
    expect(b.outs[0].progress).toBe(0);
  });

  it('a long closure (beyond the blink grace) cancels', () => {
    const m = new DwellStateMachine();
    const a = drive(m, repeat(25));
    const blink = drive(m, repeat(14, { phase: 'blink', advance: false }), a.t); // ~470 ms
    expect(blink.outs.at(-1)!.targetId).toBeNull();
    const after = drive(m, repeat(3), blink.t);
    // Starts again from scratch (acquire), the earlier dwell credit is gone.
    expect(after.outs.at(-1)!.state).toBe('TARGET_ACQUISITION');
    expect(after.outs.at(-1)!.progress).toBe(0);
  });

  it('eyes closed and tracking loss cancel', () => {
    const m = new DwellStateMachine();
    const a = drive(m, repeat(25));
    const c = drive(m, repeat(1, { phase: 'closed' }), a.t);
    expect(c.outs[0].targetId).toBeNull();
    const m2 = new DwellStateMachine();
    const a2 = drive(m2, repeat(25));
    const lost = drive(m2, repeat(10, { phase: 'lost', targetId: null }), a2.t);
    expect(lost.outs.at(-1)!.targetId).toBeNull();
  });

  it('low confidence freezes progress', () => {
    const m = new DwellStateMachine();
    const a = drive(m, repeat(20));
    const low = drive(m, repeat(10, { confidence: 0.2 }), a.t);
    expect(low.outs.every((o) => o.state === 'LOW_CONFIDENCE' && !o.selected)).toBe(true);
  });

  it('dwell duration stays within 800–1300 ms and uses no overlapping timers (one commit per dwell)', () => {
    const m = new DwellStateMachine();
    expect(m.requiredMs(1, 1)).toBe(800);
    expect(m.requiredMs(0.65, 1)).toBe(950);
    expect(m.requiredMs(0.5, 1)).toBe(1300);
    const { outs } = drive(m, Array.from({ length: 600 }, (_, i) => ({ targetId: ['A', 'B', 'C'][Math.floor(i / 60) % 3] })));
    // 10 visits of 2 s each → exactly 10 commits, each matching the key looked at
    const c = commits(outs);
    expect(c.length).toBe(10);
    expect(c).toEqual(Array.from({ length: 10 }, (_, i) => ['A', 'B', 'C'][i % 3]));
  });
});

describe('SelectionEngine V4 (mouse samples, static keys)', () => {
  const vp = { width: 1440, height: 900 };
  const rects: TargetRect[] = [
    { id: 'k1', left: 100, top: 500, width: 110, height: 90 },
    { id: 'k2', left: 218, top: 500, width: 110, height: 90 },
  ];
  const run = (x: number, y: number, ms: number) => {
    const e = new SelectionEngine({ engine: 'v4', dwell: {}, scoring: {}, fixation: DEFAULT_FIXATION, zoom: DEFAULT_ZOOM, snapToItem: true });
    const targets = staticTargets(rects);
    const sel: string[] = [];
    const focus: Array<string | null> = [];
    for (let t = 0; t < ms; t += FRAME) {
      const o = e.update({ source: 'mouse', point: { x, y }, t }, targets, vp, t);
      if (o.selected) {
        expect(o.selected).toBe(o.focusId);
        sel.push(o.selected);
      }
      focus.push(o.focusId);
    }
    return { sel, focus };
  };

  it('commits the key under a steady central gaze exactly once', () => {
    expect(run(155, 545, 4000).sel).toEqual(['k1']);
  });

  it('never commits while the gaze rests in the gap between two keys', () => {
    const r = run(214, 545, 5000);
    expect(r.sel).toEqual([]);
    expect(r.focus.every((f) => f === null)).toBe(true);
  });

  it('never commits at a key edge without entering the safe zone', () => {
    expect(run(206, 545, 5000).sel).toEqual([]);
  });
});

// ---- End to end: synthetic face → real pipeline → V4 engine ----

describe('V4 end to end (synthetic)', () => {
  const vp = { width: 1440, height: 900 };
  it('types the spec words with natural blinks, zero blink errors, repeated letters by explicit look-away', () => {
    const { calibration } = simulateCalibration('fast', vp, subject, rng(11), { saccadeMs: 200 });
    for (const w of ['hello', 'world', 'book', 'coffee', 'please', 'water']) {
      const r = simulateTyping(w, { engine: 'v4', calibration, subject, vp, rand: rng(w.length * 13), blinkIntervalMs: 2500 });
      expect(r.typed).toBe(w);
      expect(r.blinkErrors).toBe(0);
    }
    expect(keyboardRects(vp).length).toBeGreaterThan(26);
  });
});

// ---- Keyboard calibration (spec §5–§7) ----

describe('V4 keyboard calibration', () => {
  const vp = { width: 1440, height: 900 };
  const keys = keyboardKeysN(vp);

  it('V5: plans 5 fit targets at the corners and centre of the interactive area, validates on other keys incl. a suggestion card', () => {
    const plan = planKeyboardCalibration(keys)!;
    expect(plan.fit.length).toBe(5);
    expect(plan.validate.length).toBeGreaterThanOrEqual(5);
    const fitIds = new Set(plan.fit.map((f) => f.key?.id).filter(Boolean));
    for (const v of plan.validate) expect(fitIds.has(v.id)).toBe(false);
    // Top-left / top-right on the top row (suggestion cards), bottom-left / bottom-right on the last row, centre in the middle.
    const ys = plan.fit.map((f) => f.target.y);
    const xs = plan.fit.map((f) => f.target.x);
    const top = Math.min(...keys.map((k) => keyCenter(k).y));
    const bottom = Math.max(...keys.map((k) => keyCenter(k).y));
    expect(Math.min(...ys)).toBeCloseTo(top, 5);
    expect(Math.max(...ys)).toBeCloseTo(bottom, 5);
    expect(Math.min(...xs)).toBeLessThan(0.12);
    expect(Math.max(...xs)).toBeGreaterThan(0.88);
    expect(plan.validate.some((k) => k.id.startsWith('sugg-'))).toBe(true);
    const rowsY = new Set(plan.validate.map((k) => Math.round(keyCenter(k).y * 100)));
    expect(rowsY.size).toBeGreaterThanOrEqual(5);
  });

  it('judges a validation key on both axes against the real key rectangle', () => {
    const k: KeyRectN = { id: 'kb-char-101', x: 0.2, y: 0.6, w: 120 / 1440, h: 84 / 900 };
    const c = keyCenter(k);
    const at = (dxPx: number, dyPx: number) => Array.from({ length: 10 }, () => ({ x: c.x + dxPx / 1440, y: c.y + dyPx / 900 }));
    expect(validateKey(k, at(50, 0), vp)!.hit).toBe(true); // 50 px sideways: inside a 120 px key
    expect(validateKey(k, at(0, 50), vp)!.hit).toBe(false); // 50 px down: outside an 84 px key (the V3 width-only rule would pass this)
    expect(validateKey(k, at(10, 10), vp)!.safe).toBe(true);
    expect(validateKey(k, at(0, 38), vp)!.safe).toBe(false);
  });

  it('refines near the weak key with unused keys (same row first, neighbouring rows for short rows)', () => {
    const plan = planKeyboardCalibration(keys)!;
    const used = new Set([...plan.fit.map((f) => f.key?.id), ...plan.validate.map((k) => k.id)].filter((x): x is string => !!x));
    for (const weak of plan.validate) {
      const extra = refinementKeys([weak.id], keys, used);
      expect(extra.length).toBeGreaterThan(0);
      for (const e of extra) {
        expect(used.has(e.id)).toBe(false);
        expect(Math.abs(keyCenter(e).y - keyCenter(weak).y)).toBeLessThan(2.2 * weak.h);
      }
    }
    // A letter row always has unused keys of its own: refinement stays in that row.
    const letter = plan.validate.find((k) => k.id === 'kb-char-101' || k.id.startsWith('kb-char-1'))!;
    const extra = refinementKeys([letter.id], keys, used);
    for (const e of extra) expect(Math.abs(keyCenter(e).y - keyCenter(letter).y)).toBeLessThan(letter.h / 2);
  });

  it('applies a regional correction only when it improves keys it was not fitted to', () => {
    const plan = planKeyboardCalibration(keys)!;
    const r = rng(3);
    const g = () => Math.sqrt(-2 * Math.log(Math.max(r(), 1e-12))) * Math.cos(2 * Math.PI * r());
    const make = (bias: { x: number; y: number }, noisePx: number) => {
      const preds = new Map<string, { x: number; y: number }[]>();
      const res = plan.validate.map((k) => {
        const c = keyCenter(k);
        const ps = Array.from({ length: 15 }, () => ({ x: c.x + (bias.x + noisePx * g()) / vp.width, y: c.y + (bias.y + noisePx * g()) / vp.height }));
        preds.set(k.id, ps);
        return validateKey(k, ps, vp)!;
      });
      return { res, preds };
    };
    // A shared 45 px downward bias (every key misses into the row below): correction should be applied.
    const biased = make({ x: 0, y: 45 }, 6);
    expect(keyboardVerdict(biased.res, keys).pass).toBe(false);
    const fix = chooseRegional(biased.res, vp, biased.preds);
    expect(fix.kind).not.toBe('none');
    expect(fix.looAfterPx).toBeLessThan(fix.looBeforePx * 0.5);
    expect(keyboardVerdict(fix.heldOut, keys).pass).toBe(true);
    // Independent per-key scatter with no shared structure: nothing to learn, no correction.
    const rr = rng(9);
    const preds = new Map<string, { x: number; y: number }[]>();
    const scattered = plan.validate.map((k, i) => {
      const c = keyCenter(k);
      const off = { x: (rr() - 0.5) * 50, y: (i % 2 ? 1 : -1) * 20 * rr() };
      const ps = Array.from({ length: 10 }, () => ({ x: c.x + off.x / vp.width, y: c.y + off.y / vp.height }));
      preds.set(k.id, ps);
      return validateKey(k, ps, vp)!;
    });
    expect(chooseRegional(scattered, vp, preds).kind).toBe('none');
  });

  it('end to end (synthetic): keyboard calibration validates on held-out keys and hits the letters, digits and punctuation (≤ 1 miss)', () => {
    const k = keyboardRects(vp).find((r) => r.id === 'kb-char-113')!;
    const run = simulateCalibration('keyboard', vp, subject, rng(101), { saccadeMs: 200, keySize: { w: k.width, h: k.height }, keys });
    expect(run.result.keyboard).toBeDefined();
    expect(run.result.keyboard!.verdict.keys.length).toBe(5);
    expect(run.durationMs).toBeLessThan(15000);
    const rand = rng(5);
    let hits = 0;
    const letters = keys.filter((x) => x.id.startsWith('kb-char-'));
    for (const key of letters) {
      const c = keyCenter(key);
      const ps = Array.from({ length: 9 }, () => predictCalibrated(run.calibration, simulateFeatures(c, subject.base, vp, { ...subject.opts, rand }))!);
      const m = { x: ps.map((p) => p.x).sort((a, b) => a - b)[4], y: ps.map((p) => p.y).sort((a, b) => a - b)[4] };
      if (Math.abs(m.x - c.x) <= key.w / 2 && Math.abs(m.y - c.y) <= key.h / 2) hits++;
    }
    // V5 fits robust per-target aggregates: measured +25 % keys for noisy subjects,
    // at the cost of an occasional miss for very clean ones (here 38 of 39).
    expect(hits).toBeGreaterThanOrEqual(letters.length - 1);
  });
});

describe('V4 coordinate system', () => {
  const vp = { width: 1440, height: 900 };
  it('normalised ↔ CSS viewport px round-trips at the centre, left, right, top and bottom', () => {
    for (const p of [{ x: 0.5, y: 0.5 }, { x: 0, y: 0.5 }, { x: 1, y: 0.5 }, { x: 0.5, y: 0 }, { x: 0.5, y: 1 }]) {
      const px = normToViewport(p, vp);
      expect(viewportToNorm(px, vp)).toEqual(p);
    }
    expect(normToViewport({ x: 1, y: 1 }, vp)).toEqual({ x: 1440, y: 900 });
  });

  it('rect helpers use the same CSS px space as getBoundingClientRect', () => {
    const r = { left: 100, top: 500, width: 120, height: 84 };
    expect(rectContains(r, { x: 160, y: 542 })).toBe(true);
    expect(rectContains(r, { x: 221, y: 542 })).toBe(false);
    expect(withinRect(r, { x: 160, y: 542 })).toEqual({ x: 0.5, y: 0.5 });
  });

  it('mirrors only for display and scales only canvases by DPR', () => {
    expect(mirrorX(0.2)).toBeCloseTo(0.8);
    expect(mirrorX(mirrorX(0.3))).toBeCloseTo(0.3);
    expect(canvasBackingSize({ width: 320, height: 180 }, 2)).toEqual({ width: 640, height: 360 });
    expect(canvasBackingSize({ width: 320, height: 180 }, 0)).toEqual({ width: 320, height: 180 });
  });

  it('end to end: looking left/right/up/down/centre moves the estimated gaze the same way (no mirrored or inverted axis)', () => {
    const k = keyboardRects(vp).find((r) => r.id === 'kb-char-113')!;
    const cal = simulateCalibration('fast', vp, subject, rng(31), { saccadeMs: 200, keySize: { w: k.width, h: k.height } }).calibration;
    const rand = rng(4);
    const est = (x: number, y: number) => {
      const ps = Array.from({ length: 9 }, () => predictCalibrated(cal, simulateFeatures({ x, y }, subject.base, vp, { ...subject.opts, rand }))!);
      return { x: ps.reduce((a, p) => a + p.x, 0) / ps.length, y: ps.reduce((a, p) => a + p.y, 0) / ps.length };
    };
    const c = est(0.5, 0.5);
    const l = est(0.15, 0.5);
    const r = est(0.85, 0.5);
    const t = est(0.5, 0.15);
    const b = est(0.5, 0.85);
    expect(Math.abs(c.x - 0.5)).toBeLessThan(0.05);
    expect(Math.abs(c.y - 0.5)).toBeLessThan(0.05);
    expect(l.x).toBeLessThan(0.25);
    expect(r.x).toBeGreaterThan(0.75);
    expect(t.y).toBeLessThan(0.25);
    expect(b.y).toBeGreaterThan(0.75);
  });
});
