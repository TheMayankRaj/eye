import { describe, expect, it } from 'vitest';
import { assessConditions, extractGazeFeatures, isBlink } from '../src/utils/gazeEstimator';
import { makeFeatures, syntheticFace } from './helpers';

describe('extractGazeFeatures', () => {
  it('returns null without enough landmarks', () => {
    expect(extractGazeFeatures(null)).toBeNull();
    expect(extractGazeFeatures([{ x: 0, y: 0 }])).toBeNull();
  });

  it('measures the iris position relative to the eye corners', () => {
    const centered = extractGazeFeatures(syntheticFace(0.5, 0), 1)!;
    expect(centered.h).toBeCloseTo(0.5, 5);
    expect(centered.v).toBeCloseTo(0, 5);

    const right = extractGazeFeatures(syntheticFace(0.7, 0.1), 1)!;
    expect(right.h).toBeCloseTo(0.7, 5);
    expect(right.v).toBeCloseTo(0.1, 5);
  });

  it('measures eye openness (eye aspect ratio)', () => {
    expect(extractGazeFeatures(syntheticFace(0.5, 0, 0.3), 1)!.openness).toBeCloseTo(0.3, 5);
    expect(extractGazeFeatures(syntheticFace(0.5, 0, 0.05), 1)!.openness).toBeCloseTo(0.05, 5);
  });

  it('rejects implausible iris positions', () => {
    expect(extractGazeFeatures(syntheticFace(2, 0), 1)).toBeNull();
  });

  it('reports a neutral head pose for a frontal face', () => {
    const f = extractGazeFeatures(syntheticFace(0.5, 0), 1)!;
    expect(f.yaw).toBeCloseTo(0, 5);
    expect(f.pitch).toBeCloseTo(0, 5);
  });
});

describe('isBlink', () => {
  it('uses a fixed threshold without a baseline', () => {
    expect(isBlink(0.05)).toBe(true);
    expect(isBlink(0.28)).toBe(false);
  });
  it('adapts to the calibrated baseline openness', () => {
    expect(isBlink(0.15, 0.32)).toBe(true);
    expect(isBlink(0.2, 0.32)).toBe(false);
  });
});

describe('assessConditions', () => {
  it('flags dim lighting and distance problems', () => {
    expect(assessConditions(makeFeatures({ faceScale: 0.05 }), 30)).toEqual(expect.arrayContaining(['low-light', 'too-far']));
    expect(assessConditions(makeFeatures(), 120)).toEqual([]);
  });
});
