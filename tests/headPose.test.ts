import { describe, expect, it } from 'vitest';
import {
  anglesFromRotation,
  det3,
  landmarkToHeadRotation,
  orthonormalityError,
  parseTransform,
  poseFromLandmarks,
  RAD2DEG,
  rotationFromAngles,
} from '../src/tracking/headPoseEstimator';
import { NEUTRAL_HEAD, simulateFrame } from './synthetic';

const vp = { width: 1440, height: 900 };
const DEG = Math.PI / 180;

describe('rotationFromAngles / anglesFromRotation', () => {
  it('produces proper rotations', () => {
    const R = rotationFromAngles(0.3, -0.2, 0.1);
    expect(orthonormalityError(R)).toBeLessThan(1e-12);
    expect(det3(R)).toBeCloseTo(1, 12);
  });

  it('round-trips pure single-axis rotations with the documented signs', () => {
    expect(anglesFromRotation(rotationFromAngles(20 * DEG, 0, 0)).yaw * RAD2DEG).toBeCloseTo(20, 6);
    expect(anglesFromRotation(rotationFromAngles(0, 12 * DEG, 0)).pitch * RAD2DEG).toBeCloseTo(12, 6); // + = up
    expect(anglesFromRotation(rotationFromAngles(0, 0, -9 * DEG)).roll * RAD2DEG).toBeCloseTo(-9, 6);
  });
});

describe('parseTransform', () => {
  it('reads a column-major MediaPipe matrix', () => {
    const head = { ...NEUTRAL_HEAD, yaw: 14, pitch: 5, tx: 3, tz: -48 };
    const { matrix } = simulateFrame({ x: 0.5, y: 0.5 }, head, vp, { layout: 'column' });
    const p = parseTransform(matrix)!;
    expect(p.source).toBe('matrix');
    expect(p.yaw * RAD2DEG).toBeCloseTo(14, 4);
    expect(p.pitch * RAD2DEG).toBeCloseTo(5, 4);
    expect(p.tx).toBeCloseTo(3, 6);
    expect(p.tz).toBeCloseTo(-48, 6);
  });

  it('detects row-major storage and gives the same pose', () => {
    const head = { ...NEUTRAL_HEAD, yaw: -11, pitch: -3, roll: 4 };
    const col = parseTransform(simulateFrame({ x: 0.5, y: 0.5 }, head, vp, { layout: 'column' }).matrix)!;
    const row = parseTransform(simulateFrame({ x: 0.5, y: 0.5 }, head, vp, { layout: 'row' }).matrix)!;
    expect(row.yaw).toBeCloseTo(col.yaw, 9);
    expect(row.pitch).toBeCloseTo(col.pitch, 9);
    expect(row.roll).toBeCloseTo(col.roll, 9);
    expect(row.tz).toBeCloseTo(col.tz, 9);
  });

  it('removes a uniform scale', () => {
    const { matrix } = simulateFrame({ x: 0.5, y: 0.5 }, { ...NEUTRAL_HEAD, yaw: 8 }, vp);
    const d = Array.from(matrix!.data);
    for (const c of [0, 1, 2]) for (const r of [0, 1, 2]) d[c * 4 + r] *= 1.7;
    const p = parseTransform({ data: d })!;
    expect(p.yaw * RAD2DEG).toBeCloseTo(8, 4);
    expect(orthonormalityError(p.R)).toBeLessThan(1e-9);
  });

  it('rejects invalid matrices', () => {
    expect(parseTransform(null)).toBeNull();
    expect(parseTransform({ data: [1, 2, 3] })).toBeNull();
    const id = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 5, 1]; // tz > 0: behind the camera
    expect(parseTransform({ data: id })).toBeNull();
    const shear = [1, 0.5, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, -50, 1];
    expect(parseTransform({ data: shear })).toBeNull();
    expect(parseTransform({ data: [NaN, ...new Array(15).fill(0)] })).toBeNull();
  });
});

describe('poseFromLandmarks fallback', () => {
  it('recovers the sign and rough size of yaw and pitch', () => {
    const lmYaw = simulateFrame({ x: 0.5, y: 0.5 }, { ...NEUTRAL_HEAD, pitch: 0, yaw: 15 }, vp).landmarks!;
    const lmPitch = simulateFrame({ x: 0.5, y: 0.5 }, { ...NEUTRAL_HEAD, pitch: 10, yaw: 0 }, vp).landmarks!;
    const a = poseFromLandmarks(lmYaw, 1280 / 720)!;
    const b = poseFromLandmarks(lmPitch, 1280 / 720)!;
    expect(a.source).toBe('landmarks');
    expect(a.yaw * RAD2DEG).toBeGreaterThan(8);
    expect(a.yaw * RAD2DEG).toBeLessThan(22);
    expect(b.pitch * RAD2DEG).toBeGreaterThan(5);
    expect(orthonormalityError(a.R)).toBeLessThan(1e-9);
  });
});

describe('landmarkToHeadRotation', () => {
  it('maps landmark-space head axes back to the canonical frame', () => {
    const R = rotationFromAngles(0.4, 0.2, -0.1);
    const Q = landmarkToHeadRotation(R);
    // Head +x axis in camera space is R·ex; in landmark space (y,z flipped) it is C·R·ex.
    const ex = [R[0], -R[3], -R[6]];
    const back = [Q[0] * ex[0] + Q[1] * ex[1] + Q[2] * ex[2], Q[3] * ex[0] + Q[4] * ex[1] + Q[5] * ex[2], Q[6] * ex[0] + Q[7] * ex[1] + Q[8] * ex[2]];
    expect(back[0]).toBeCloseTo(1, 9);
    expect(back[1]).toBeCloseTo(0, 9);
    expect(back[2]).toBeCloseTo(0, 9);
  });
});
