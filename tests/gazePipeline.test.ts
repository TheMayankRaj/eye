import { beforeAll, describe, expect, it } from 'vitest';
import type { GazeCalibration } from '../src/calibration/calibrationEngine';
import { GazePipeline, OUT_OF_RANGE_HOLD_MS } from '../src/tracking/gazePipeline';
import { rng } from './helpers';
import { NEUTRAL_HEAD, simulateCalibration, simulateFeatures } from './synthetic';

const vp = { width: 1440, height: 900 };
let cal: GazeCalibration;

beforeAll(() => {
  cal = simulateCalibration('quick', vp, { base: NEUTRAL_HEAD, opts: { noisePx: 0.2, irisNoisePx: 0.3 } }, rng(11)).calibration;
});

const frame = (t: number, target = { x: 0.5, y: 0.5 }, head = NEUTRAL_HEAD, opts = {}) => ({
  t,
  faceDetected: true,
  features: simulateFeatures(target, head, vp, opts),
});

describe('GazePipeline (V2)', () => {
  it('reports no-face and drops the point', () => {
    const p = new GazePipeline();
    expect(p.process({ t: 0, faceDetected: false, features: null }, vp)).toMatchObject({ status: 'no-face', point: null });
  });

  it('requires calibration before producing a point', () => {
    const p = new GazePipeline();
    const s = p.process(frame(0), vp);
    expect(s.status).toBe('uncalibrated');
    expect(s.point).toBeNull();
  });

  it('tracks a fixation to within a key width and reaches the fixation state', () => {
    const p = new GazePipeline();
    p.setCalibration(cal);
    const target = { x: 0.3, y: 0.7 };
    const rand = rng(12);
    let s = p.process(frame(0, target, NEUTRAL_HEAD, { rand, noisePx: 0.2 }), vp);
    for (let t = 33; t < 1000; t += 33) s = p.process(frame(t, target, NEUTRAL_HEAD, { rand, noisePx: 0.2 }), vp);
    expect(s.status).toBe('ok');
    expect(Math.hypot(s.point!.x - target.x * vp.width, s.point!.y - target.y * vp.height)).toBeLessThan(80);
    expect(s.fixation.state).toBe('fixation');
    expect(s.raw).not.toBeNull();
    expect(s.modelPoint).not.toBeNull();
  });

  it('keeps the point steady while the head turns and the eyes stay on target', () => {
    const p = new GazePipeline();
    p.setCalibration(cal);
    const target = { x: 0.5, y: 0.5 };
    const errs: number[] = [];
    for (let t = 0; t < 2000; t += 33) {
      const head = { ...NEUTRAL_HEAD, yaw: 10 * Math.sin(t / 400) };
      const s = p.process(frame(t, target, head), vp);
      if (t > 300) errs.push(Math.hypot(s.point!.x - vp.width / 2, s.point!.y - vp.height / 2));
    }
    expect(Math.max(...errs)).toBeLessThan(90);
  });

  it('holds the last point through a blink instead of jumping', () => {
    const p = new GazePipeline();
    p.setCalibration(cal);
    let s = p.process(frame(0), vp);
    for (let t = 33; t < 500; t += 33) s = p.process(frame(t), vp);
    const before = s.point;
    const b = p.process(frame(533, { x: 0.5, y: 0.5 }, NEUTRAL_HEAD, { opennessLeft: 0.03, opennessRight: 0.03 }), vp);
    expect(b.status).toBe('blink');
    expect(b.point).toEqual(before);
    expect(b.fixation.state).toBe('blink');
  });

  it('uses a validated single eye when one eye is closed', () => {
    const p = new GazePipeline();
    p.setCalibration(cal);
    const s = p.process(frame(0, { x: 0.5, y: 0.5 }, NEUTRAL_HEAD, { opennessRight: 0.03 }), vp);
    expect(s.status).not.toBe('blink');
    expect(s.used).toBe('left');
  });

  it('reports out-of-range only after the pose stays outside for a while', () => {
    const p = new GazePipeline();
    p.setCalibration(cal);
    const far = { ...NEUTRAL_HEAD, tz: -25 };
    expect(p.process(frame(0, { x: 0.5, y: 0.5 }, far), vp).status).not.toBe('out-of-range');
    const s = p.process(frame(OUT_OF_RANGE_HOLD_MS + 50, { x: 0.5, y: 0.5 }, far), vp);
    expect(s.status).toBe('out-of-range');
    expect(s.outOfRange).toMatch(/distance/);
  });

  it('applies the drift offset', () => {
    const p = new GazePipeline({ filter: 'ema', emaSmoothing: 0 });
    p.setCalibration(cal);
    const a = p.process(frame(0), vp).raw!;
    p.setCorrection({ x: 0.05, y: 0 }, { x: 1, y: 1 });
    const b = p.process(frame(33), vp).raw!;
    expect(b.x - a.x).toBeCloseTo(0.05 * vp.width, 0);
  });

  it('runs the unchanged V1 engine when engine = legacy', () => {
    const p = new GazePipeline({ engine: 'legacy' });
    p.setCalibration(cal);
    const s = p.process(frame(0), vp);
    expect(s.used).toBe('legacy');
    expect(s.status).toBe('ok');
  });
});
