import { describe, expect, it } from 'vitest';
import { fitGazeModel, predictWithModel, rawFeatures, type TrainingSample } from '../src/tracking/gazeRegression';
import { fuseGaze, isFallbackValid, type FusionModels } from '../src/tracking/binocularFusion';
import { targetKey } from '../src/calibration/calibrationEngine';
import { rng } from './helpers';
import { NEUTRAL_HEAD, pxError, sessionHead, simulateFeatures } from './synthetic';

const vp = { width: 1440, height: 900 };
const aspect = vp.width / vp.height;

function trainingSet(seed: number, noise = 0.3): TrainingSample[] {
  const rand = rng(seed);
  const out: TrainingSample[] = [];
  const xs = [0.06, 0.35, 0.65, 0.94];
  const ys = [0.08, 0.36, 0.64, 0.92];
  for (const y of ys)
    for (const x of xs) {
      for (let i = 0; i < 20; i++) {
        const target = { x, y };
        const head = sessionHead(i % 2 ? 'yaw' : 'neutral', i, 20, NEUTRAL_HEAD, rand);
        out.push({ features: simulateFeatures(target, head, vp, { rand, noisePx: noise, irisNoisePx: noise }), target, fold: targetKey(target), group: targetKey(target) });
      }
    }
  return out;
}

describe('fitGazeModel', () => {
  const samples = trainingSet(1);

  it('needs enough rows and folds', () => {
    expect(fitGazeModel(samples.slice(0, 30), 'both', { aspect })).toBeNull();
    const oneTarget = samples.filter((s) => s.fold === samples[0].fold);
    expect(fitGazeModel(oneTarget, 'both', { aspect })).toBeNull();
  });

  it('compares candidate models with leave-one-target-out CV and keeps the scores', () => {
    const m = fitGazeModel(samples, 'both', { aspect })!;
    const kinds = new Set(m.candidates.map((c) => c.kind));
    expect(kinds.has('linear')).toBe(true);
    expect(kinds.has('poly')).toBe(true);
    expect(kinds.has('poly-rbf')).toBe(true);
    const best = Math.min(...m.candidates.map((c) => c.cvError));
    expect(m.cvError).toBeLessThanOrEqual(best * 1.05 + 1e-12);
    expect(m.cvError).toBeLessThan(0.05);
  });

  it('predicts unseen targets under head rotation', () => {
    const m = fitGazeModel(samples, 'both', { aspect })!;
    const rand = rng(77);
    for (const t of [{ x: 0.5, y: 0.5 }, { x: 0.2, y: 0.8 }, { x: 0.8, y: 0.2 }]) {
      const f = simulateFeatures(t, { ...NEUTRAL_HEAD, yaw: 8 }, vp, { rand });
      expect(pxError(predictWithModel(m, f)!, t, vp)).toBeLessThan(60);
    }
  });

  it('prefers a nonlinear model when the mapping is nonlinear', () => {
    // Warp the targets so a linear map cannot fit them.
    const warped = samples.map((s) => ({ ...s, target: { x: s.target.x ** 2, y: s.target.y } }));
    const m = fitGazeModel(warped, 'both', { aspect })!;
    expect(m.kind).not.toBe('linear');
  });

  it('builds single-eye models that need only that eye', () => {
    const m = fitGazeModel(samples, 'left', { aspect })!;
    const f = { ...samples[0].features, right: null };
    expect(rawFeatures(f, 'both')).toBeNull();
    expect(predictWithModel(m, f)).not.toBeNull();
  });
});

describe('binocular fusion', () => {
  const samples = trainingSet(2);
  const both = fitGazeModel(samples, 'both', { aspect });
  const left = fitGazeModel(samples, 'left', { aspect });
  const right = fitGazeModel(samples, 'right', { aspect });
  const models: FusionModels = { both, left, right, leftValidated: isFallbackValid(left, both), rightValidated: isFallbackValid(right, both) };
  const f = simulateFeatures({ x: 0.3, y: 0.4 }, NEUTRAL_HEAD, vp);

  it('validates single-eye fallbacks against the binocular error', () => {
    expect(models.leftValidated).toBe(true);
    expect(isFallbackValid(null, both)).toBe(false);
    const bad = { ...left!, cvError: both!.cvError * 3 };
    expect(isFallbackValid(bad, both)).toBe(false);
  });

  it('uses both eyes when both are good', () => {
    const r = fuseGaze(models, f, 0.9, 0.9);
    expect(r.used).toMatch(/both|fused/);
    expect(r.point).not.toBeNull();
    expect(r.confidence).toBeGreaterThan(0.6);
  });

  it('falls back to one validated eye when the other is unusable', () => {
    const r = fuseGaze(models, { ...f, right: null }, 0.9, 0);
    expect(r.used).toBe('left');
    expect(r.point).not.toBeNull();
  });

  it('refuses an unvalidated single eye', () => {
    const r = fuseGaze({ ...models, leftValidated: false }, { ...f, right: null }, 0.9, 0);
    expect(r.point).toBeNull();
  });

  it('down-weights a low-confidence eye', () => {
    const r = fuseGaze(models, f, 0.9, 0.1);
    expect(r.used).not.toBe('both');
    expect(r.point).not.toBeNull();
  });
});
