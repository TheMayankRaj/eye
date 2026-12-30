import { describe, expect, it } from 'vitest';
import {
  CALIBRATION_POINTS,
  evaluateValidation,
  filterStableSamples,
  fitCalibration,
  gradeQuality,
  predictGaze,
  ridgeRegression,
  solveLinearSystem,
  userMoved,
  viewportChanged,
  type CalibrationSample,
} from '../src/utils/calibration';
import { makeFeatures, rng } from './helpers';

/** A plausible "true" eye model: screen position → eye features. */
function eyeFor(x: number, y: number, noise: () => number) {
  return makeFeatures({
    h: 0.6 - 0.2 * x + 0.02 * (x - 0.5) ** 2 + noise() * 0.003,
    v: -0.05 + 0.08 * y + noise() * 0.003,
    openness: 0.33 - 0.06 * y + noise() * 0.004,
    yaw: noise() * 0.01,
    pitch: noise() * 0.01,
  });
}

function buildSamples(seed = 1): CalibrationSample[] {
  const r = rng(seed);
  const noise = () => r() * 2 - 1;
  const samples: CalibrationSample[] = [];
  for (const target of CALIBRATION_POINTS) {
    for (let i = 0; i < 20; i++) samples.push({ features: eyeFor(target.x, target.y, noise), target });
  }
  return samples;
}

describe('linear algebra', () => {
  it('solves a linear system', () => {
    const x = solveLinearSystem(
      [
        [2, 1],
        [1, 3],
      ],
      [5, 10],
    );
    expect(x[0]).toBeCloseTo(1);
    expect(x[1]).toBeCloseTo(3);
  });

  it('ridge regression recovers a linear relationship', () => {
    const X = [0, 1, 2, 3, 4].map((v) => [1, v]);
    const y = [0, 1, 2, 3, 4].map((v) => 2 + 3 * v);
    const w = ridgeRegression(X, y, 1e-9);
    expect(w[0]).toBeCloseTo(2, 4);
    expect(w[1]).toBeCloseTo(3, 4);
  });
});

describe('fitCalibration', () => {
  it('maps eye features to screen positions accurately on held-out points', () => {
    const model = fitCalibration(buildSamples(), { viewport: { width: 1440, height: 900 } });
    const r = rng(99);
    const noise = () => r() * 2 - 1;
    for (const [x, y] of [
      [0.3, 0.3],
      [0.7, 0.4],
      [0.5, 0.75],
    ]) {
      const p = predictGaze(model, eyeFor(x, y, noise));
      expect(Math.abs(p.x - x)).toBeLessThan(0.05);
      expect(Math.abs(p.y - y)).toBeLessThan(0.05);
    }
  });

  it('records a baseline openness and the reference position', () => {
    const model = fitCalibration(buildSamples(), { viewport: { width: 1000, height: 800 } });
    expect(model.baselineOpenness).toBeGreaterThan(0.25);
    expect(model.reference.viewport).toEqual({ width: 1000, height: 800 });
    expect(model.reference.faceScale).toBeCloseTo(0.15);
  });

  it('refuses to fit with too few samples', () => {
    expect(() => fitCalibration(buildSamples().slice(0, 10))).toThrow();
  });
});

describe('filterStableSamples', () => {
  it('removes outliers caused by saccades or glitches', () => {
    const steady = Array.from({ length: 20 }, (_, i) => makeFeatures({ h: 0.5 + (i % 3) * 0.002, v: 0.01 }));
    const withOutliers = [...steady, makeFeatures({ h: 0.8, v: 0.01 }), makeFeatures({ h: 0.5, v: 0.3 })];
    const kept = filterStableSamples(withOutliers);
    expect(kept).toHaveLength(20);
  });
});

describe('validation', () => {
  it('computes pixel error and grades quality', () => {
    const report = evaluateValidation(
      [
        { target: { x: 0.3, y: 0.3 }, predicted: { x: 0.3, y: 0.3 } },
        { target: { x: 0.7, y: 0.3 }, predicted: { x: 0.75, y: 0.3 } },
      ],
      { width: 1000, height: 1000 },
    );
    expect(report.maxErrorPx).toBeCloseTo(50);
    expect(report.meanErrorPx).toBeCloseTo(25);
    expect(report.quality).toBe('excellent');
    expect(gradeQuality(8)).toBe('good');
    expect(gradeQuality(12)).toBe('fair');
    expect(gradeQuality(30)).toBe('poor');
  });
});

describe('calibration invalidation', () => {
  it('detects significant window size changes', () => {
    expect(viewportChanged({ width: 1000, height: 800 }, { width: 1020, height: 790 })).toBe(false);
    expect(viewportChanged({ width: 1000, height: 800 }, { width: 700, height: 800 })).toBe(true);
  });

  it('detects the user moving relative to the camera', () => {
    const model = fitCalibration(buildSamples());
    expect(userMoved(model, makeFeatures())).toBeNull();
    expect(userMoved(model, makeFeatures({ faceScale: 0.25 }))).toBe('distance');
    expect(userMoved(model, makeFeatures({ cx: 0.8 }))).toBe('position');
  });
});
