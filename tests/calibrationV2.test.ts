import { describe, expect, it } from 'vitest';
import {
  buildPlan,
  filterMotion,
  filterNeutral,
  fitGazeCalibration,
  keyboardTargets,
  poseOutOfRange,
  StepCollector,
  type CalibrationStep,
} from '../src/calibration/calibrationEngine';
import { buildQualityReport, type ValidationRecord } from '../src/calibration/calibrationValidator';
import { estimateDriftOffset, MIN_DRIFT_SAMPLES } from '../src/calibration/driftCorrection';
import { rng } from './helpers';
import { NEUTRAL_HEAD, predictV2, sessionHead, simulateCalibration, simulateFeatures } from './synthetic';

const vp = { width: 1440, height: 900 };
const noBaselines = { left: null, right: null };

describe('buildPlan', () => {
  it('quick: 9 neutral targets plus centre head sweeps; validation on separate targets', () => {
    const p = buildPlan('quick', null);
    expect(p.fit.filter((s) => s.session === 'neutral')).toHaveLength(9);
    expect(p.fit.filter((s) => s.session !== 'neutral').map((s) => s.session).sort()).toEqual(['pitch', 'translate', 'yaw']);
    const fitKeys = new Set(p.fit.map((s) => `${s.target.x},${s.target.y}`));
    expect(p.validate.some((s) => fitKeys.has(`${s.target.x},${s.target.y}`))).toBe(false);
  });

  it('precision: 16 grid + keyboard targets + yaw/pitch/translate sessions', () => {
    const kb = { x: 0.05, y: 0.6, w: 0.9, h: 0.35 };
    const p = buildPlan('precision', kb);
    const neutral = p.fit.filter((s) => s.session === 'neutral');
    expect(neutral.length).toBe(16 + keyboardTargets(kb).length);
    for (const s of ['yaw', 'pitch', 'translate']) expect(p.fit.filter((x) => x.session === s).length).toBe(5);
    expect(p.validate.some((s) => s.session !== 'neutral')).toBe(true);
  });

  it('uses 300–500 ms settle and 800–1500 ms collection for fixation targets', () => {
    for (const s of buildPlan('precision', null).fit.filter((x) => x.session === 'neutral')) {
      expect(s.settleMs).toBeGreaterThanOrEqual(300);
      expect(s.settleMs).toBeLessThanOrEqual(500);
      expect(s.collectMs).toBeGreaterThanOrEqual(800);
      expect(s.collectMs).toBeLessThanOrEqual(1500);
    }
  });
});

describe('sample filtering', () => {
  const rand = rng(3);
  const frames = Array.from({ length: 30 }, () => simulateFeatures({ x: 0.4, y: 0.4 }, NEUTRAL_HEAD, vp, { rand, noisePx: 0.3 }));

  it('MAD filter drops a glance away but keeps the fixation', () => {
    const glance = simulateFeatures({ x: 0.95, y: 0.1 }, NEUTRAL_HEAD, vp);
    const kept = filterNeutral([...frames, glance, glance]);
    expect(kept).not.toContain(glance);
    expect(kept.length).toBeGreaterThanOrEqual(26);
  });

  it('motion filter keeps a smooth head sweep but drops a spike', () => {
    const sweep = Array.from({ length: 40 }, (_, i) => simulateFeatures({ x: 0.5, y: 0.5 }, sessionHead('yaw', i, 40, NEUTRAL_HEAD, rand), vp, { rand }));
    const spike = simulateFeatures({ x: 0.05, y: 0.95 }, NEUTRAL_HEAD, vp);
    const input = [...sweep.slice(0, 20), spike, ...sweep.slice(20)];
    const kept = filterMotion(input);
    expect(kept).not.toContain(spike);
    expect(kept.length).toBeGreaterThanOrEqual(36);
  });
});

describe('StepCollector', () => {
  const step = (session: CalibrationStep['session']): CalibrationStep => buildPlan('quick', null).fit.find((s) => s.session === session)!;

  it('settles, collects, then finishes for a steady fixation', () => {
    const s = step('neutral');
    const c = new StepCollector(s);
    const rand = rng(4);
    const phases = new Set<string>();
    let t = 0;
    for (; t < s.maxMs; t += 33) {
      const u = c.push(simulateFeatures(s.target, NEUTRAL_HEAD, vp, { rand, noisePx: 0.2 }), t, noBaselines);
      phases.add(u.phase);
      if (u.phase === 'done') break;
    }
    expect([...phases]).toEqual(['settle', 'collect', 'done']);
    expect(t).toBeLessThan(s.settleMs + s.collectMs + 100);
    expect(c.result.length).toBeGreaterThanOrEqual(s.minSamples);
  });

  it('asks for more head movement when the user keeps still during a yaw session', () => {
    const s = step('yaw');
    const c = new StepCollector(s);
    let warning: string | null = null;
    for (let t = 0; t < s.settleMs + s.collectMs + 200; t += 33) warning = c.push(simulateFeatures(s.target, NEUTRAL_HEAD, vp), t, noBaselines).warning ?? warning;
    expect(warning).toMatch(/turn your head/i);
  });

  it('retries when the face is missing for the whole step', () => {
    const s = step('neutral');
    const c = new StepCollector(s);
    let last = '';
    for (let t = 0; t <= s.maxMs + 33; t += 33) last = c.push(null, t, noBaselines).phase;
    expect(last).toBe('retry');
  });
});

describe('fitGazeCalibration (synthetic subject)', () => {
  it('refuses too few targets', () => {
    const p = buildPlan('quick', null);
    const f = simulateFeatures({ x: 0.5, y: 0.5 }, NEUTRAL_HEAD, vp);
    const samples = p.fit.slice(0, 3).flatMap((step) => Array.from({ length: 20 }, () => ({ features: f, step })));
    expect(() => fitGazeCalibration(samples, 'quick', vp)).toThrow(/Too few/);
  });

  const { calibration } = simulateCalibration('quick', vp, { base: NEUTRAL_HEAD, opts: { noisePx: 0.25, irisNoisePx: 0.35 } }, rng(5));

  it('fits binocular, single-eye and legacy models', () => {
    expect(calibration.models.both).not.toBeNull();
    expect(calibration.models.left).not.toBeNull();
    expect(calibration.models.right).not.toBeNull();
    expect(calibration.legacy).not.toBeNull();
    expect(calibration.poseSource).toBe('matrix');
    expect(calibration.baselines.left).toBeCloseTo(0.3, 1);
  });

  it('flags a head pose far outside the calibrated range', () => {
    const inRange = simulateFeatures({ x: 0.5, y: 0.5 }, NEUTRAL_HEAD, vp);
    const far = simulateFeatures({ x: 0.5, y: 0.5 }, { ...NEUTRAL_HEAD, yaw: 40 }, vp);
    const close = simulateFeatures({ x: 0.5, y: 0.5 }, { ...NEUTRAL_HEAD, tz: -25 }, vp);
    expect(poseOutOfRange(calibration, inRange)).toBeNull();
    expect(poseOutOfRange(calibration, far)).toMatch(/yaw/);
    expect(poseOutOfRange(calibration, close)).toMatch(/distance/);
  });

  it('produces a quality report from validation predictions only', () => {
    const rand = rng(6);
    const plan = buildPlan('quick', null);
    const records: ValidationRecord[] = plan.validate.map((step) => ({
      step,
      predictions: Array.from({ length: 25 }, (_, i) => predictV2(calibration, simulateFeatures(step.target, sessionHead(step.session, i, 25, NEUTRAL_HEAD, rand), vp, { rand, noisePx: 0.25, irisNoisePx: 0.35 }))!),
    }));
    const r = buildQualityReport(records, vp, { w: 110, h: 110 });
    expect(r.samples).toBe(4 * 25);
    expect(r.meanErrorPx).toBeGreaterThan(0);
    expect(r.medianErrorPx).toBeLessThanOrEqual(r.rmseErrorPx);
    expect(r.headMotionErrorPx).not.toBeNull();
    expect(r.hitRateLarge).toBeGreaterThanOrEqual(r.hitRate);
    expect(['qwerty', 'large-keys', 'larger-display']).toContain(r.recommendation);
  });
});

describe('buildQualityReport recommendations', () => {
  const step = (x: number, y: number): CalibrationStep => ({ ...buildPlan('quick', null).validate[0], target: { x, y } });
  const jitter = (t: { x: number; y: number }, r: number) =>
    Array.from({ length: 20 }, (_, i) => ({ x: t.x + (r * Math.cos(i)) / vp.width, y: t.y + (r * Math.sin(i)) / vp.height }));

  it('recommends QWERTY when errors are well inside a key', () => {
    const recs = [step(0.3, 0.3), step(0.7, 0.7)].map((s) => ({ step: s, predictions: jitter(s.target, 15) }));
    expect(buildQualityReport(recs, vp, { w: 100, h: 100 }).recommendation).toBe('qwerty');
  });

  it('recommends large keys, then a larger display (never a reduced keyboard) as error grows', () => {
    const mid = [step(0.3, 0.3), step(0.7, 0.7)].map((s) => ({ step: s, predictions: jitter(s.target, 60) }));
    const big = [step(0.3, 0.3), step(0.7, 0.7)].map((s) => ({ step: s, predictions: jitter(s.target, 160) }));
    expect(buildQualityReport(mid, vp, { w: 100, h: 100 }).recommendation).toBe('large-keys');
    const r = buildQualityReport(big, vp, { w: 100, h: 100 });
    expect(r.recommendation).toBe('larger-display');
    expect(r.problems.join(' ')).toMatch(/larger display/i);
  });

  it('reports nothing measured when there were no head-motion targets', () => {
    const recs = [step(0.3, 0.3)].map((s) => ({ step: s, predictions: jitter(s.target, 10) }));
    expect(buildQualityReport(recs, vp, { w: 100, h: 100 }).headMotionErrorPx).toBeNull();
  });
});

describe('estimateDriftOffset', () => {
  const aspect = vp.width / vp.height;
  const around = (c: { x: number; y: number }, r: number, n = 30) => Array.from({ length: n }, (_, i) => ({ x: c.x + r * Math.cos(i), y: c.y + r * Math.sin(i) }));

  it('estimates a pure offset from one reference target', () => {
    const d = estimateDriftOffset(around({ x: 0.55, y: 0.46 }, 0.005), { x: 0.5, y: 0.5 }, aspect);
    expect(d.accepted).toBe(true);
    expect(d.offset.x).toBeCloseTo(-0.05, 2);
    expect(d.offset.y).toBeCloseTo(0.04, 2);
  });

  it('rejects too few samples, unsteady gaze and implausibly large drift', () => {
    expect(estimateDriftOffset(around({ x: 0.5, y: 0.5 }, 0.001, MIN_DRIFT_SAMPLES - 1), { x: 0.5, y: 0.5 }, aspect).accepted).toBe(false);
    expect(estimateDriftOffset(around({ x: 0.5, y: 0.5 }, 0.2), { x: 0.5, y: 0.5 }, aspect).accepted).toBe(false);
    const far = estimateDriftOffset(around({ x: 0.85, y: 0.5 }, 0.002), { x: 0.5, y: 0.5 }, aspect);
    expect(far.accepted).toBe(false);
    expect(far.reason).toMatch(/full calibration/);
  });
});
