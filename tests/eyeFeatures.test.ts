import { describe, expect, it } from 'vitest';
import { extractFrameFeatures } from '../src/tracking/eyeFeatureExtractor';
import { eyeQuality, RunningMedian } from '../src/tracking/trackingConfidence';
import { NEUTRAL_HEAD, simulateFeatures, simulateFrame } from './synthetic';

const vp = { width: 1440, height: 900 };

describe('extractFrameFeatures', () => {
  it('returns null without a full landmark set', () => {
    expect(extractFrameFeatures({ landmarks: null, videoWidth: 640, videoHeight: 480 })).toBeNull();
    expect(extractFrameFeatures({ landmarks: [{ x: 0, y: 0, z: 0 }], videoWidth: 640, videoHeight: 480 })).toBeNull();
  });

  it('measures each eye independently and moves h/v with gaze', () => {
    const left = simulateFeatures({ x: 0.1, y: 0.5 }, NEUTRAL_HEAD, vp);
    const right = simulateFeatures({ x: 0.9, y: 0.5 }, NEUTRAL_HEAD, vp);
    const up = simulateFeatures({ x: 0.5, y: 0.1 }, NEUTRAL_HEAD, vp);
    const down = simulateFeatures({ x: 0.5, y: 0.9 }, NEUTRAL_HEAD, vp);
    for (const e of ['left', 'right'] as const) {
      expect(left[e]!.h).toBeGreaterThan(right[e]!.h + 0.1); // screen-left = camera +x = image-right… iris shifts consistently
      expect(down[e]!.v).toBeGreaterThan(up[e]!.v + 0.05);
      expect(left[e]!.openness).toBeCloseTo(0.3, 2);
    }
    expect(left.pose.source).toBe('matrix');
    expect(left.legacy).not.toBeNull();
  });

  it('removes head roll from the eye-local frame (iris fixed in the head → features unchanged)', () => {
    // Gaze straight ahead along the head's own axis is independent of where the
    // screen is, so compare the eye-local features for the same head-relative gaze
    // under different roll: keep the target co-rotating with the head by using a
    // very distant target straight ahead of the face.
    const base = simulateFeatures({ x: 0.5, y: 0.5 }, { ...NEUTRAL_HEAD, pitch: 0, ty: 0 }, vp, { screenWidthCm: 0.001 });
    const rolled = simulateFeatures({ x: 0.5, y: 0.5 }, { ...NEUTRAL_HEAD, pitch: 0, ty: 0, roll: 15 }, vp, { screenWidthCm: 0.001 });
    expect(rolled.left!.openness).toBeCloseTo(base.left!.openness, 3);
    expect(rolled.right!.openness).toBeCloseTo(base.right!.openness, 3);
  });

  it('keeps eye-local geometry approximately stable under head yaw and translation', () => {
    const a = simulateFeatures({ x: 0.5, y: 0.5 }, NEUTRAL_HEAD, vp);
    const b = simulateFeatures({ x: 0.5, y: 0.5 }, { ...NEUTRAL_HEAD, yaw: 20, tx: 6, tz: -45 }, vp);
    // Not exact: MediaPipe-style landmark depth is only weak-perspective, so the
    // 3D de-rotation leaves a few-percent residual at large head turns.
    expect(Math.abs(b.left!.openness / a.left!.openness - 1)).toBeLessThan(0.08);
    expect(Math.abs(b.right!.openness / a.right!.openness - 1)).toBeLessThan(0.08);
    // Turning the head foreshortens the two eyes differently in the image.
    expect(Math.abs(b.left!.foreshortening - b.right!.foreshortening)).toBeGreaterThan(0.01);
  });

  it('falls back to landmark pose when the matrix is missing', () => {
    const f = simulateFeatures({ x: 0.5, y: 0.5 }, NEUTRAL_HEAD, vp, { noMatrix: true });
    expect(f.pose.source).toBe('landmarks');
    expect(f.left).not.toBeNull();
  });

  it('reads blink blendshapes', () => {
    const f = extractFrameFeatures(simulateFrame({ x: 0.5, y: 0.5 }, NEUTRAL_HEAD, vp, { opennessLeft: 0.04 }))!;
    expect(f.blink!.left).toBeGreaterThan(0.9);
    expect(f.blink!.right).toBeLessThan(0.1);
  });
});

describe('eyeQuality', () => {
  const open = simulateFeatures({ x: 0.5, y: 0.5 }, NEUTRAL_HEAD, vp);
  it('rates a clearly visible open eye highly', () => {
    const q = eyeQuality(open.left, 0.3, 0.02);
    expect(q.closed).toBe(false);
    expect(q.confidence).toBeGreaterThan(0.7);
  });

  it('flags a closed eye from geometry or from the blendshape', () => {
    const closed = simulateFeatures({ x: 0.5, y: 0.5 }, NEUTRAL_HEAD, vp, { opennessLeft: 0.05 });
    expect(eyeQuality(closed.left, 0.3, NaN).closed).toBe(true);
    expect(eyeQuality(open.left, 0.3, 0.95).closed).toBe(true);
  });

  it('gives zero confidence for a missing eye', () => {
    expect(eyeQuality(null, 0.3, NaN).confidence).toBe(0);
  });
});

describe('RunningMedian', () => {
  it('tracks the median of the last N values', () => {
    const m = new RunningMedian(12);
    for (let i = 0; i < 9; i++) m.push(i);
    expect(m.get()).toBeNull(); // needs ≥10 values
    [100, 101, 102, 103].forEach((v) => m.push(v)); // window keeps the last 12: 1…8, 100…103
    expect(m.get()).toBe(7); // upper-middle element of 12 sorted values
    m.push(NaN);
    expect(m.get()).toBe(7); // upper-middle element of 12 sorted values
  });
});
