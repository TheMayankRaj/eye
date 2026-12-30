import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { buildPlan } from '../src/calibration/calibrationEngine';
import { clearCalibration, currentFingerprint, fingerprintMismatch, loadCalibration, MAX_AGE_MS, saveCalibration } from '../src/calibration/calibrationStore';
import { estimateCorrection, MIN_SAMPLES, wantsThreePoints, type CorrectionRecord } from '../src/calibration/quickCorrection';
import { SelectionEngine, staticTargets, type SelectionSample } from '../src/interaction/selectionEngine';
import { DEFAULT_ZOOM, pickZoomKeys, ZoomTrigger } from '../src/keyboard/keyboardZoom';
import { WordPredictor } from '../src/keyboard/wordPrediction';
import { BlinkGuard, DEFAULT_BLINK_GUARD } from '../src/tracking/blinkGuard';
import { DEFAULT_FIXATION, type FixationState } from '../src/tracking/fixationDetector';
import { cameraDistanceCm } from '../src/tracking/geometricGaze';
import { AdaptiveKalman2D } from '../src/tracking/kalmanFilter';
import { DEFAULT_SETTINGS, sanitizeSettings, SETTINGS_VERSION } from '../src/utils/settings';
import { rng } from './helpers';
import { NEUTRAL_HEAD, simulateCalibration, simulateFeatures, type SimSubject } from './synthetic';
import { keyboardRects, simulateTyping } from './typingSim';

const vp = { width: 1440, height: 900 };
const SUBJECT: SimSubject = { base: NEUTRAL_HEAD, opts: { noisePx: 0.25, irisNoisePx: 0.35, kappaLeft: [1, 0.5], kappaRight: [-1, 0.5], lidDrag: 0.4 } };
const gauss = (r: () => number) => Math.sqrt(-2 * Math.log(Math.max(r(), 1e-12))) * Math.cos(2 * Math.PI * r());

describe('geometric gaze model', () => {
  it('estimates camera distance from the eye span, decreasing as the user leans in', () => {
    const far = cameraDistanceCm(simulateFeatures({ x: 0.5, y: 0.5 }, { ...NEUTRAL_HEAD, tz: -65 }, vp))!;
    const near = cameraDistanceCm(simulateFeatures({ x: 0.5, y: 0.5 }, { ...NEUTRAL_HEAD, tz: -45 }, vp))!;
    expect(near).toBeLessThan(far);
    expect(far / near).toBeGreaterThan(1.25);
  });
});

describe('fast calibration (CalibrationRunner)', () => {
  it('plans 5 targets (centre + corners), a head sweep and 3 separate validation targets', () => {
    const plan = buildPlan('fast', null);
    const neutral = plan.fit.filter((s) => s.session === 'neutral');
    expect(neutral).toHaveLength(5);
    expect(plan.fit.some((s) => s.session === 'circle')).toBe(true);
    expect(plan.validate).toHaveLength(3);
    const key = (p: { x: number; y: number }) => `${p.x},${p.y}`;
    const cal = new Set(neutral.map((s) => key(s.target)));
    for (const v of plan.validate) expect(cal.has(key(v.target))).toBe(false);
    for (const s of neutral) {
      expect(s.settleMs).toBeGreaterThanOrEqual(200);
      expect(s.settleMs).toBeLessThanOrEqual(350);
    }
  });

  it('finishes in 5–9 s of simulated time, selects the geometric model and validates on unseen targets', () => {
    const r = simulateCalibration('fast', vp, SUBJECT, rng(3), { saccadeMs: 200 });
    expect(r.durationMs).toBeGreaterThan(4000);
    expect(r.durationMs).toBeLessThan(9000);
    expect(r.calibration.models.both?.kind).toBe('geo');
    expect(r.result.report.samples).toBeGreaterThan(0);
    expect(r.result.validationPassed).toBe(true);
  });

  it('never succeeds on a timer: with the face missing the runner keeps waiting or fails', async () => {
    const { CalibrationRunner } = await import('../src/calibration/calibrationRunner');
    const runner = new CalibrationRunner({ mode: 'fast', keyboard: null, viewport: vp, keySize: { w: 110, h: 90 } });
    for (let t = 0; t < 60000; t += 33) {
      runner.push(null, t);
      if (runner.phase === 'failed') break;
    }
    expect(runner.result).toBeNull();
  });
});

describe('BlinkGuard', () => {
  const open = { ratio: 1, score: 0.05 };
  const shut = { ratio: 0.1, score: 0.9 };

  it('holds the pre-blink point for a short blink, then reopens on the same point', () => {
    const g = new BlinkGuard();
    let t = 0;
    for (; t < 500; t += 33) {
      expect(g.update(t, open).phase).toBe('open');
      g.record(t, { x: 300, y: 300 }, 1);
    }
    // Closing frames would drag gaze downwards — the guard holds instead.
    let u = g.update(t, { ratio: 0.6, score: 0.3 });
    expect(u.phase).toBe('blink');
    expect(u.holdPoint).toEqual({ x: 300, y: 300 });
    t += 33;
    u = g.update(t, shut);
    expect(u.phase).toBe('blink');
    t += 33;
    u = g.update(t, open);
    t += 33;
    u = g.update(t, open);
    expect(u.phase).toBe('open');
    expect(u.reopened).toBe(true);
    expect(u.holdPoint).toEqual({ x: 300, y: 300 });
    expect(g.stats).toEqual({ blinks: 1, extended: 0 });
  });

  it('classifies a closure beyond the grace window as extended and needs a recovery period', () => {
    const g = new BlinkGuard();
    let t = 0;
    g.update(t, open);
    t += 33;
    g.update(t, shut);
    for (t += 33; t < DEFAULT_BLINK_GUARD.graceMs + 120; t += 33) g.update(t, shut);
    expect(g.phase).toBe('closed');
    let u = g.update(t, open);
    u = g.update((t += 33), open);
    expect(u.phase).toBe('recovering');
    for (t += 33; t < 2000 && u.phase !== 'open'; t += 33) u = g.update(t, open);
    expect(u.phase).toBe('open');
    expect(g.stats.extended).toBe(1);
  });

  it('detects the onset early from a rapid openness drop', () => {
    const g = new BlinkGuard();
    g.update(0, { ratio: 1, score: 0 });
    expect(g.update(33, { ratio: 0.85, score: 0 }).phase).toBe('blink');
  });
});

describe('AdaptiveKalman2D', () => {
  it('reduces fixation jitter and follows a saccade within a few frames', () => {
    const k = new AdaptiveKalman2D();
    const r = rng(9);
    let sq = 0;
    let n = 0;
    let caught = -1;
    for (let i = 0; i < 120; i++) {
      const truth = i < 60 ? 400 : 1000;
      const o = k.filter({ x: truth + 25 * gauss(r), y: 450 + 25 * gauss(r) }, i * 33);
      if (i >= 20 && i < 60) {
        sq += (o.x - 400) ** 2 + (o.y - 450) ** 2;
        n++;
      }
      if (i >= 60 && caught < 0 && Math.abs(o.x - 1000) < 60) caught = i - 60;
    }
    const raw = 25 * Math.SQRT2;
    expect(Math.sqrt(sq / n)).toBeLessThan(raw * 0.6);
    expect(caught).toBeGreaterThanOrEqual(0);
    expect(caught).toBeLessThanOrEqual(3);
  });

  it('uses real timestamps (a dropped frame does not break tracking)', () => {
    const k = new AdaptiveKalman2D();
    for (let i = 0; i < 30; i++) k.filter({ x: 500, y: 500 }, i * 33);
    const o = k.filter({ x: 500, y: 500 }, 30 * 33 + 400);
    expect(Math.hypot(o.x - 500, o.y - 500)).toBeLessThan(2);
  });
});

describe('quick correction', () => {
  const recs = (target: { x: number; y: number }, shift: { x: number; y: number }, scale = 1, n = 20, r = rng(1)): CorrectionRecord => ({
    target,
    predictions: Array.from({ length: n }, () => ({
      x: 0.5 + (target.x - 0.5) / scale + shift.x + 0.002 * gauss(r),
      y: 0.5 + (target.y - 0.5) / scale + shift.y + 0.002 * gauss(r),
    })),
  });
  const none = { offset: { x: 0, y: 0 }, scale: { x: 1, y: 1 } };

  it('estimates a pure offset from the centre dot', () => {
    const res = estimateCorrection([recs({ x: 0.5, y: 0.5 }, { x: -0.03, y: 0.02 })], vp, none);
    expect(res.accepted).toBe(true);
    expect(res.points).toBe(1);
    expect(res.offset.x).toBeCloseTo(0.03, 2);
    expect(res.offset.y).toBeCloseTo(-0.02, 2);
    expect(res.errorAfterPx).toBeLessThan(res.errorBeforePx);
  });

  it('recovers offset and scale from three dots (distance change)', () => {
    const targets = [
      { x: 0.5, y: 0.5 },
      { x: 0.18, y: 0.22 },
      { x: 0.82, y: 0.78 },
    ];
    const res = estimateCorrection(targets.map((t, i) => recs(t, { x: 0.01, y: 0 }, 1.12, 20, rng(i + 4))), vp, none);
    expect(res.accepted).toBe(true);
    expect(res.scale.x).toBeGreaterThan(1.05);
    expect(res.scale.y).toBeGreaterThan(1.05);
    expect(res.errorAfterPx).toBeLessThan(10);
  });

  it('asks for three dots after a large one-point change or a distance change', () => {
    const small = estimateCorrection([recs({ x: 0.5, y: 0.5 }, { x: 0.01, y: 0 })], vp, none);
    const big = estimateCorrection([recs({ x: 0.5, y: 0.5 }, { x: 0.08, y: 0 })], vp, none);
    expect(wantsThreePoints(small, null)).toBe(false);
    expect(wantsThreePoints(small, 'distance')).toBe(true);
    expect(wantsThreePoints(big, null)).toBe(true);
  });

  it('rejects scattered gaze, too few samples and implausible changes', () => {
    const r = rng(2);
    const scattered: CorrectionRecord = { target: { x: 0.5, y: 0.5 }, predictions: Array.from({ length: 30 }, () => ({ x: 0.5 + 0.2 * gauss(r), y: 0.5 + 0.2 * gauss(r) })) };
    expect(estimateCorrection([scattered], vp, none).accepted).toBe(false);
    expect(estimateCorrection([recs({ x: 0.5, y: 0.5 }, { x: 0, y: 0 }, 1, MIN_SAMPLES - 2)], vp, none).accepted).toBe(false);
    const huge = estimateCorrection([recs({ x: 0.5, y: 0.5 }, { x: 0.3, y: 0 })], vp, none);
    expect(huge.accepted).toBe(false);
    expect(huge.recommendFull).toBe(true);
  });
});

describe('calibration store', () => {
  let store: Record<string, string>;
  beforeEach(() => {
    store = {};
    vi.stubGlobal('localStorage', {
      getItem: (k: string) => store[k] ?? null,
      setItem: (k: string, v: string) => (store[k] = v),
      removeItem: (k: string) => delete store[k],
    });
    vi.stubGlobal('window', { innerWidth: 1440, innerHeight: 900, devicePixelRatio: 2, screen: { width: 1512, height: 982 } });
  });
  afterEach(() => vi.unstubAllGlobals());

  const cal = () => simulateCalibration('fast', vp, SUBJECT, rng(5), { saccadeMs: 200 }).calibration;

  it('round-trips a calibration for the same setup', () => {
    const fp = currentFingerprint({ deviceId: 'cam1', width: 1280, height: 720 });
    saveCalibration(cal(), fp);
    const r = loadCalibration(fp);
    expect(r?.ok).toBe(true);
  });

  it('invalidates on a different camera, resolution, screen or window size, and when too old', () => {
    const fp = currentFingerprint({ deviceId: 'cam1', width: 1280, height: 720 });
    saveCalibration(cal(), fp);
    expect(fingerprintMismatch(fp, { ...fp, cameraId: 'cam2' })).toMatch(/camera/);
    expect(fingerprintMismatch(fp, { ...fp, videoW: 640, videoH: 480 })).toMatch(/resolution/);
    expect(fingerprintMismatch(fp, { ...fp, screenW: 1920 })).toMatch(/screen/);
    expect(fingerprintMismatch(fp, { ...fp, viewportW: 900 })).toMatch(/window/);
    expect(loadCalibration({ ...fp, cameraId: 'cam2' })?.ok).toBe(false);
    expect(loadCalibration(fp, Date.now() + MAX_AGE_MS + 1)?.ok).toBe(false);
    clearCalibration();
    expect(loadCalibration(fp)).toBeNull();
  });
});

describe('keyboard zoom', () => {
  const rects = keyboardRects(vp);
  const zoomable = (id: string) => id.startsWith('kb-char-');

  it('opens only after a steady, ambiguous fixation with no active dwell, then observes a cooldown', () => {
    const z = new ZoomTrigger(DEFAULT_ZOOM);
    const base = { ambiguous: true, fixating: true, dwellProgress: 0, ranked: ['kb-char-103', 'kb-char-104'], isZoomable: zoomable };
    let opened = -1;
    for (let t = 0; t < 1200; t += 33)
      if (z.update({ ...base, now: t })) {
        opened = t;
        break;
      }
    expect(opened).toBeGreaterThanOrEqual(DEFAULT_ZOOM.delayMs);
    z.closed(opened);
    expect(z.update({ ...base, now: opened + 100 })).toBe(false);
    // Never during a saccade or an active dwell.
    const z2 = new ZoomTrigger(DEFAULT_ZOOM);
    for (let t = 0; t < 2000; t += 33) {
      expect(z2.update({ ...base, now: t, fixating: false })).toBe(false);
      expect(z2.update({ ...base, now: t, dwellProgress: 0.3 })).toBe(false);
    }
  });

  it('offers 3–6 letter keys around the fixation', () => {
    const g = rects.find((r) => r.id === 'kb-char-103')!;
    const at = { x: g.left + g.width, y: g.top + g.height / 2 };
    const keys = pickZoomKeys(rects, at, zoomable);
    expect(keys.length).toBeGreaterThanOrEqual(3);
    expect(keys.length).toBeLessThanOrEqual(6);
    expect(keys.map((k) => k.id)).toContain('kb-char-103');
    expect(keys.map((k) => k.id)).toContain('kb-char-104');
  });
});

describe('SelectionEngine (V3)', () => {
  const rects = keyboardRects(vp);
  const targets = staticTargets(rects, { zoomable: (id) => id.startsWith('kb-char-') });
  const keyCentre = (id: string) => {
    const r = rects.find((x) => x.id === id)!;
    return { x: r.left + r.width / 2, y: r.top + r.height / 2 };
  };
  const fix = (p: { x: number; y: number }, ms: number): FixationState => ({ state: 'fixation', durationMs: ms, dispersionPx: 4, velocityPx: 0, centroid: p, recent: [p] });
  const sample = (p: { x: number; y: number }, t: number, extra: Partial<Extract<SelectionSample, { source: 'eye' }>> = {}): SelectionSample => ({
    source: 'eye',
    t,
    captureT: t,
    point: p,
    raw: p,
    confidence: 0.9,
    fixation: fix(p, 300),
    blocked: false,
    paused: false,
    blink: false,
    closed: false,
    ...extra,
  });
  const engine = () => new SelectionEngine({ engine: 'v3', dwell: {}, scoring: {}, fixation: DEFAULT_FIXATION, zoom: { ...DEFAULT_ZOOM, enabled: false }, snapToItem: true });

  it('a blink during dwell freezes progress and never selects another key', () => {
    const e = engine();
    const h = keyCentre('kb-char-104');
    const below = keyCentre('kb-char-110'); // N, the key a dragged iris would land on
    let t = 0;
    let progress = 0;
    for (; t < 400; t += 33) progress = e.update(sample(h, t), targets, vp, t).progress;
    const selected: string[] = [];
    for (let i = 0; i < 6; i++, t += 33) {
      const o = e.update(sample(below, t, { blink: true }), targets, vp, t);
      expect(o.progress).toBeGreaterThanOrEqual(progress - 1e-9);
      expect(o.progress).toBeLessThanOrEqual(progress + 1e-9);
      if (o.selected) selected.push(o.selected);
    }
    for (; t < 3000 && !selected.length; t += 33) {
      const o = e.update(sample(h, t), targets, vp, t);
      if (o.selected) selected.push(o.selected);
    }
    expect(selected).toEqual(['kb-char-104']);
  });

  it('an extended closure cancels the active dwell', () => {
    const e = engine();
    const h = keyCentre('kb-char-104');
    let t = 0;
    for (; t < 400; t += 33) e.update(sample(h, t), targets, vp, t);
    const o = e.update({ ...sample(h, t), point: null, closed: true } as SelectionSample, targets, vp, t);
    expect(o.progress).toBe(0);
    expect(o.selected).toBeNull();
  });

  it('types HELLO, GOOD, BOOK and COFFEE end to end (synthetic face → pipeline → engine), with natural blinks', () => {
    const { calibration } = simulateCalibration('fast', vp, SUBJECT, rng(11), { saccadeMs: 200 });
    for (const w of ['hello', 'good', 'book', 'coffee']) {
      const r = simulateTyping(w, { engine: 'v3', calibration, subject: SUBJECT, vp, rand: rng(w.length * 13), blinkIntervalMs: 2500 });
      expect(r.typed).toBe(w);
      expect(r.blinkErrors).toBe(0);
    }
  });
});

describe('word prediction (3 cards)', () => {
  const p = new WordPredictor({ hinglish: false, personalization: false });
  const words = (t: string) => p.suggest(t, 3).map((s) => s.word.toLowerCase());

  it('HE → HE, HELLO, HELP', () => expect(words('HE')).toEqual(['he', 'hello', 'help']));
  it('THAN → THANK, THANKS, THANK YOU', () => expect(words('THAN')).toEqual(['thank', 'thanks', 'thank you']));
  it('I NEED → HELP, WATER, FOOD', () => expect(words('I NEED ')).toEqual(['help', 'water', 'food']));
  it('always returns at most three cards', () => {
    for (const t of ['', 'I', 'GOO', 'xyzq ']) expect(p.suggest(t, 3).length).toBeLessThanOrEqual(3);
  });
});

describe('settings migration', () => {
  it('moves untouched V2 defaults to V5 and keeps deliberate choices', () => {
    const v2 = { engine: 'v2', filter: 'one-euro', allowRepeat: false, dwellFastMs: 800, dwellNormalMs: 1100, dwellSlowMs: 1550, cursorSize: 44, calibrationMode: 'quick', smoothing: 0.5 };
    const s = sanitizeSettings(v2);
    expect(s.settingsVersion).toBe(SETTINGS_VERSION);
    expect(s.engine).toBe('v5');
    expect(s.filter).toBe('kalman');
    expect(s.allowRepeat).toBe(false);
    expect(s.dwellFastMs).toBe(DEFAULT_SETTINGS.dwellFastMs);
    expect(s.calibrationMode).toBe('keyboard');
    expect(s.smoothing).toBe(0.5);
    const legacy = sanitizeSettings({ engine: 'legacy', settingsVersion: 2 });
    expect(legacy.engine).toBe('legacy');
  });

  it('does not touch V4 settings', () => {
    const s = sanitizeSettings({ ...DEFAULT_SETTINGS, engine: 'v2', filter: 'one-euro' });
    expect(s.engine).toBe('v2');
    expect(s.filter).toBe('one-euro');
  });

  it('moves the V3 default engine to V5, disables hold-to-repeat, keeps a deliberate V2 choice', () => {
    const v3 = sanitizeSettings({ settingsVersion: 3, engine: 'v3', allowRepeat: true, dwellFastMs: 650, dwellNormalMs: 900, dwellSlowMs: 1350 });
    expect(v3.engine).toBe('v5');
    expect(sanitizeSettings({ settingsVersion: 4, engine: 'v4' }).engine).toBe('v5');
    expect(sanitizeSettings({ settingsVersion: 4, engine: 'v3' }).engine).toBe('v3');
    expect(v3.allowRepeat).toBe(false);
    expect(v3.dwellFastMs).toBe(800);
    const chosen = sanitizeSettings({ settingsVersion: 3, engine: 'v2' });
    expect(chosen.engine).toBe('v2');
  });
});
