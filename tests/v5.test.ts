/**
 * V5 unit tests: engine-B (appearance) preprocessing, the appearance regression
 * family, no clamping / off-screen status, setup fingerprint (zoom / DPR /
 * resize) and the dwell-state names. The ONNX model itself is exercised in the
 * browser smoke test, not here (it needs real eye images).
 */
import { beforeAll, describe, expect, it } from 'vitest';
import {
  CROP,
  CROP_SCALE,
  EYE_CORNERS,
  POSE_VARIANTS,
  cropQuality,
  eyeBoxes,
  headPoseInput,
  sampleCrop,
  unrollGaze,
  type PixelSource,
} from '../src/tracking/appearanceGaze';
import { appearanceFeatures, fitGazeModel, isAppearance, predictWithModel, type TrainingSample } from '../src/tracking/gazeRegression';
import { GazePipeline, onScreen } from '../src/tracking/gazePipeline';
import { fingerprintMismatch, type SetupFingerprint } from '../src/calibration/calibrationStore';
import { FIT_OPTIONS, targetKey, type GazeCalibration } from '../src/calibration/calibrationEngine';
import { aggregateFeatures, aggregateSamples } from '../src/calibration/aggregateFrames';
import { chooseEngineOnKeys, ENGINE_B_MARGIN, predictCalibrated } from '../src/calibration/calibrationRunner';
import { keyCenter } from '../src/calibration/keyboardCalibration';
import { keyboardKeysN, keyboardRects } from './typingSim';
import type { FrameFeatures } from '../src/tracking/eyeFeatureExtractor';
import { rng } from './helpers';
import { NEUTRAL_HEAD, sessionHead, simulateCalibration, simulateFeatures } from './synthetic';

type Lm = { x: number; y: number; z: number };
const W = 640;
const H = 480;

/** 478 landmarks with the four eye corners placed (normalised to the frame). */
function landmarks(rightEye: [Lm, Lm], leftEye: [Lm, Lm]): Lm[] {
  const lm: Lm[] = Array.from({ length: 478 }, () => ({ x: 0.5, y: 0.5, z: 0 }));
  lm[EYE_CORNERS.subjectRight[0]] = rightEye[0];
  lm[EYE_CORNERS.subjectRight[1]] = rightEye[1];
  lm[EYE_CORNERS.subjectLeft[0]] = leftEye[0];
  lm[EYE_CORNERS.subjectLeft[1]] = leftEye[1];
  return lm;
}
const P = (xPx: number, yPx: number): Lm => ({ x: xPx / W, y: yPx / H, z: 0 });

/** RGBA image whose red channel = x and green channel = y (clamped to 255). */
function gradientImage(w = W, h = H): PixelSource {
  const data = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      data[i] = x % 256;
      data[i + 1] = y % 256;
      data[i + 2] = 77;
      data[i + 3] = 255;
    }
  return { data, width: w, height: h };
}

const plane = CROP * CROP;
const at = (crop: Float32Array, channel: 'b' | 'g' | 'r', u: number, v: number) => crop[(channel === 'b' ? 0 : channel === 'g' ? 1 : 2) * plane + v * CROP + u];

describe('Engine B preprocessing', () => {
  // Un-mirrored camera frame: the subject's RIGHT eye appears on the image LEFT.
  const lm = landmarks([P(200, 240), P(240, 240)], [P(300, 240), P(340, 240)]);

  it('assigns the subject’s left eye to the image-right corners and sizes crops 1.8× the eye width', () => {
    const b = eyeBoxes(lm, W, H)!;
    expect(b.right.cx).toBeCloseTo(220, 6);
    expect(b.left.cx).toBeCloseTo(320, 6);
    expect(b.left.side).toBeCloseTo(CROP_SCALE * 40, 6);
    expect(b.roll).toBeCloseTo(0, 9);
  });

  it('measures roll from the eye line (positive = clockwise on screen, y down)', () => {
    const tilted = landmarks([P(200, 230), P(240, 235)], [P(300, 245), P(340, 250)]);
    const b = eyeBoxes(tilted, W, H)!;
    expect(b.roll).toBeGreaterThan(0);
    expect(b.roll).toBeCloseTo(Math.atan2(247.5 - 232.5, 320 - 220), 9);
  });

  it('rejects missing landmarks and eyes too small to crop', () => {
    expect(eyeBoxes(null, W, H)).toBeNull();
    expect(eyeBoxes(lm.slice(0, 400), W, H)).toBeNull();
    expect(eyeBoxes(landmarks([P(200, 240), P(203, 240)], [P(300, 240), P(303, 240)]), W, H)).toBeNull();
  });

  it('samples a 60×60 BGR crop without flipping: image-right is crop-right and image-down is crop-down', () => {
    const img = gradientImage();
    const box = { cx: 150, cy: 120, side: 72 }; // inside the 0–255 gradient range (no wrap)
    const out = new Float32Array(3 * plane);
    sampleCrop(img, box, 0, out);
    // Red (= image x) grows left→right along u; green (= image y) grows top→bottom along v; blue is constant.
    expect(at(out, 'r', CROP - 1, 30)).toBeGreaterThan(at(out, 'r', 0, 30) + 60);
    expect(at(out, 'g', 30, CROP - 1)).toBeGreaterThan(at(out, 'g', 30, 0) + 60);
    expect(at(out, 'b', 10, 10)).toBeCloseTo(77, 3);
    // The crop centre is the box centre.
    expect(at(out, 'r', 30, 30)).toBeCloseTo(150, -0.5);
    expect(at(out, 'g', 30, 30)).toBeCloseTo(120, -0.5);
  });

  it('roll-aligns the crop: with a 90° eye line, crop-right follows image-down', () => {
    const img = gradientImage();
    const out = new Float32Array(3 * plane);
    sampleCrop(img, { cx: 200, cy: 200, side: 60 }, Math.PI / 2, out);
    // Along u, image y (green) increases and image x (red) stays put.
    expect(at(out, 'g', CROP - 1, 30) - at(out, 'g', 0, 30)).toBeGreaterThan(50);
    expect(Math.abs(at(out, 'r', CROP - 1, 30) - at(out, 'r', 0, 30))).toBeLessThan(1);
  });

  it('handles any frame size and an offset source region (no out-of-bounds reads)', () => {
    const small = gradientImage(100, 80);
    const out = new Float32Array(3 * plane);
    expect(() => sampleCrop(small, { cx: 300, cy: 240, side: 70 }, 0.2, out, 0, { x: 250, y: 200 })).not.toThrow();
    expect(out.every((v) => Number.isFinite(v) && v >= 0 && v <= 255)).toBe(true);
  });

  const fill = (fn: (u: number, v: number) => number) => {
    const c = new Float32Array(3 * plane);
    for (let v = 0; v < CROP; v++)
      for (let u = 0; u < CROP; u++) {
        const y = fn(u, v);
        c[v * CROP + u] = y;
        c[plane + v * CROP + u] = y;
        c[2 * plane + v * CROP + u] = y;
      }
    return c;
  };

  it('accepts a textured eye-like crop and rejects flat, blurred and glare crops', () => {
    const r = rng(3);
    const eye = fill((u, v) => 120 + 70 * Math.sin(u / 2) * Math.cos(v / 3) + 20 * r() - (Math.hypot(u - 30, v - 30) < 8 ? 80 : 0));
    const q = cropQuality(eye);
    expect(q.reason).toBeNull();
    expect(q.score).toBeGreaterThan(0);
    expect(cropQuality(fill(() => 128)).reason).toBe('low contrast / occluded');
    expect(cropQuality(fill((u) => 60 + 2.5 * u)).reason).toBe('blurred'); // contrast but no detail
    const glare = fill((u, v) => (u < 30 && v < 30 ? 255 : 120 + 70 * Math.sin(u / 2) * Math.cos(v / 3)));
    expect(cropQuality(glare).reason).toBe('reflection');
  });

  it('undoes the roll alignment and returns a unit vector', () => {
    const v: [number, number, number] = [0.3, -0.2, -0.93];
    for (const roll of [-0.4, 0, 0.25, 1.1]) {
      // Express v in the roll-aligned crop frame, then undo it.
      const c = Math.cos(roll);
      const s = Math.sin(roll);
      const crop = [v[0] * c - v[1] * s, v[0] * s + v[1] * c, v[2]];
      const back = unrollGaze(crop, roll);
      const n = Math.hypot(...v);
      back.forEach((x, i) => expect(x).toBeCloseTo(v[i] / n, 9));
      expect(Math.hypot(...back)).toBeCloseTo(1, 9);
    }
    expect(unrollGaze([0, 0, 2], 0.3)).toEqual([0, 0, 1]);
  });

  it('builds the head-pose input in degrees with roll 0, one variant per sign convention', () => {
    expect(POSE_VARIANTS.length).toBe(5);
    const zero = POSE_VARIANTS.findIndex(([a, b]) => a === 0 && b === 0);
    headPoseInput(0.1, -0.2, zero).forEach((v) => expect(Math.abs(v)).toBe(0));
    const plus = POSE_VARIANTS.findIndex(([a, b]) => a === 1 && b === 1);
    const [y, p, r] = headPoseInput(Math.PI / 18, -Math.PI / 36, plus);
    expect(y).toBeCloseTo(10, 9);
    expect(p).toBeCloseTo(-5, 9);
    expect(r).toBe(0);
  });
});

describe('Engine B personal mapping (regression family "app")', () => {
  const vp = { width: 1440, height: 900 };
  const aspect = vp.width / vp.height;
  const VARIANT = 2;

  /** A synthetic appearance ray toward the target (camera at top centre, ~60 cm), plus noise in degrees. */
  function withAppearance(f: FrameFeatures, target: { x: number; y: number }, noiseDeg: number, rand: () => number, variant = VARIANT): FrameFeatures {
    const n = () => (rand() - 0.5) * 2 * (noiseDeg * Math.PI) / 180;
    const ax = Math.atan2((target.x - 0.5) * 34, 60) + n();
    const ay = Math.atan2(-(target.y * 21 + 1), 60) + n();
    const g: [number, number, number] = [Math.sin(ax), Math.sin(ay), -Math.cos(ax) * Math.cos(ay)];
    return { ...f, appearance: { gaze: g, variant, quality: 1, ms: 5 } };
  }

  function samples(seed: number, landmarkNoise: number, appNoiseDeg: number): TrainingSample[] {
    const rand = rng(seed);
    const out: TrainingSample[] = [];
    for (const y of [0.1, 0.37, 0.63, 0.9])
      for (const x of [0.06, 0.35, 0.65, 0.94])
        for (let i = 0; i < 20; i++) {
          const target = { x, y };
          const head = sessionHead(i % 2 ? 'yaw' : 'neutral', i, 20, NEUTRAL_HEAD, rand);
          const f = simulateFeatures(target, head, vp, { rand, noisePx: landmarkNoise, irisNoisePx: landmarkNoise });
          out.push({ features: withAppearance(f, target, appNoiseDeg, rand), target, fold: targetKey(target), group: targetKey(target) });
        }
    return out;
  }

  it('builds features only for the matching pose variant', () => {
    const f = samples(1, 0.2, 0.5)[0].features;
    expect(appearanceFeatures(f, VARIANT)).toHaveLength(4);
    expect(appearanceFeatures(f, VARIANT + 1)).toBeNull();
    expect(appearanceFeatures({ ...f, appearance: null }, VARIANT)).toBeNull();
  });

  it('is chosen when it is clearly more accurate than the landmark models (held-out CV)', () => {
    const s = samples(2, 2.2, 0.3); // very noisy iris landmarks, clean appearance rays
    const m = fitGazeModel(s, 'both', { aspect, families: ['geo', 'raw', 'app'] })!;
    expect(isAppearance(m.kind)).toBe(true);
    expect(m.appVariant).toBe(VARIANT);
    const landmarkOnly = fitGazeModel(s, 'both', { aspect, families: ['geo', 'raw'] })!;
    expect(m.cvError).toBeLessThan(landmarkOnly.cvError);
    // It predicts an unseen target from the appearance ray.
    const rand = rng(9);
    const t = { x: 0.5, y: 0.5 };
    const f = withAppearance(simulateFeatures(t, NEUTRAL_HEAD, vp, { rand }), t, 0, rand);
    const p = predictWithModel(m, f)!;
    expect(Math.hypot((p.x - t.x) * vp.width, (p.y - t.y) * vp.height)).toBeLessThan(60);
    // No appearance output for this frame → no prediction from this model (the fusion falls back).
    expect(predictWithModel(m, { ...f, appearance: null })).toBeNull();
  });

  it('is NOT chosen when its rays are noisier than the landmarks', () => {
    const s = samples(3, 0.2, 6);
    const m = fitGazeModel(s, 'both', { aspect, families: ['geo', 'raw', 'app'] })!;
    expect(isAppearance(m.kind)).toBe(false);
    expect(m.candidates.some((c) => isAppearance(c.kind))).toBe(true); // it was evaluated
  });

  it('is never fitted for a single eye (the model needs both crops)', () => {
    const m = fitGazeModel(samples(4, 2.2, 0.3), 'left', { aspect, families: ['geo', 'raw', 'app'] });
    expect(m?.candidates.some((c) => isAppearance(c.kind)) ?? false).toBe(false);
  });
});

describe('V5 never clamps: off-screen gaze selects nothing', () => {
  const vp = { width: 1440, height: 900 };
  let cal: GazeCalibration;
  beforeAll(() => {
    cal = simulateCalibration('quick', vp, { base: NEUTRAL_HEAD, opts: { noisePx: 0.2, irisNoisePx: 0.3 } }, rng(11)).calibration;
  });
  const run = (engine: 'v5' | 'v4', target: { x: number; y: number }) => {
    const p = new GazePipeline({ engine });
    p.setCalibration(cal);
    const rand = rng(5);
    let s = p.process({ t: 0, faceDetected: true, features: simulateFeatures(target, NEUTRAL_HEAD, vp, { rand }) }, vp);
    for (let t = 33; t < 1200; t += 33) s = p.process({ t, faceDetected: true, features: simulateFeatures(target, NEUTRAL_HEAD, vp, { rand }) }, vp);
    return s;
  };

  it('reports a look below the screen as off-screen with the true (unclamped) point', () => {
    const s = run('v5', { x: 0.5, y: 1.25 });
    expect(s.status).toBe('off-screen');
    expect(s.point!.y).toBeGreaterThan(vp.height);
    expect(onScreen(s.point!, vp)).toBe(false);
  });

  it('V4 (kept for comparison) clamps the same look onto the bottom edge', () => {
    const s = run('v4', { x: 0.5, y: 1.25 });
    expect(s.point!.y).toBeLessThanOrEqual(vp.height);
    expect(s.status).not.toBe('off-screen');
  });

  it('an on-screen look is ok under V5', () => {
    const s = run('v5', { x: 0.3, y: 0.8 });
    expect(s.status).toBe('ok');
    expect(onScreen(s.point!, vp)).toBe(true);
  });
});

describe('Setup changes invalidate a saved calibration (zoom, DPR, resize)', () => {
  const base: SetupFingerprint = { viewportW: 1440, viewportH: 900, dpr: 2, screenW: 1440, screenH: 900, cameraId: 'cam', videoW: 1280, videoH: 720 };
  it('browser zoom (changes CSS px per device px → DPR) is detected', () => {
    // 125 % zoom on a 2× display: DPR 2.5, the CSS viewport shrinks to 80 %.
    expect(fingerprintMismatch(base, { ...base, dpr: 2.5, viewportW: 1152, viewportH: 720 })).toMatch(/scaling/);
  });
  it('a window resize beyond 12 % is detected, a small one is not', () => {
    expect(fingerprintMismatch(base, { ...base, viewportH: 760 })).toMatch(/window size/);
    expect(fingerprintMismatch(base, { ...base, viewportH: 880 })).toBeNull();
  });
  it('a different camera resolution is detected', () => {
    expect(fingerprintMismatch(base, { ...base, videoW: 640, videoH: 480 })).toMatch(/resolution/);
  });
});

describe('Robust per-target aggregation before fitting (V5.1)', () => {
  const vp = { width: 1440, height: 900 };
  const noisy = { base: { ...NEUTRAL_HEAD, yaw: -3, tz: -65 }, opts: { noisePx: 0.6, irisNoisePx: 0.9, lidDrag: 0.6, kappaLeft: [2, -1] as [number, number], kappaRight: [-1.5, 1.2] as [number, number] } };

  it('aggregateFeatures takes the component-wise median and keeps categorical fields', () => {
    const rand = rng(3);
    const frames = Array.from({ length: 9 }, () => simulateFeatures({ x: 0.4, y: 0.6 }, NEUTRAL_HEAD, vp, { rand, noisePx: 0.8, irisNoisePx: 1 }));
    frames[4] = { ...frames[4], left: { ...frames[4].left!, h: 99 } }; // an outlier frame
    const a = aggregateFeatures(frames);
    const hs = frames.map((f) => f.left!.h).sort((x, y) => x - y);
    expect(a.left!.h).toBeCloseTo(hs[4], 12);
    expect(a.left!.h).toBeLessThan(2); // the outlier does not pull it
    expect(a.pose.source).toBe(frames[0].pose.source);
    expect(a.toHead).toHaveLength(9);
  });

  it('groups by target and pose variant and replaces each chunk by one row', () => {
    const rand = rng(4);
    const mk = (target: { x: number; y: number }, variant: number | null) => ({
      features: { ...simulateFeatures(target, NEUTRAL_HEAD, vp, { rand }), appearance: variant === null ? null : { gaze: [0, 0, -1] as [number, number, number], variant, quality: 1, ms: 1 } },
      key: `${target.x}`,
    });
    const s = [...Array.from({ length: 12 }, (_, i) => mk({ x: 0.2, y: 0.5 }, i % 2)), ...Array.from({ length: 8 }, () => mk({ x: 0.8, y: 0.5 }, null))];
    const one = aggregateSamples(s, (x) => x.key, 1000);
    expect(one).toHaveLength(3); // target 0.2 × variants {0, 1} + target 0.8
    expect(one.filter((x) => x.features.appearance?.variant === 1)).toHaveLength(1);
    expect(aggregateSamples(s, (x) => x.key, 4)).toHaveLength(2 + 2 + 2); // 6 + 6 + 8 frames in chunks of ~4
    expect(aggregateSamples(s, (x) => x.key, 1)).toBe(s);
  });

  it('measurably reduces the key error of a noisy subject (vs. per-frame fitting)', () => {
    const keys = keyboardKeysN(vp, 'v5');
    const k = keyboardRects(vp).find((r) => r.id === 'kb-char-113')!;
    const run = (aggregate: boolean) => {
      FIT_OPTIONS.aggregate = aggregate;
      let hits = 0;
      for (const seed of [101, 202, 303]) {
        const r = simulateCalibration('keyboard', vp, noisy, rng(seed), { saccadeMs: 200, keySize: { w: k.width, h: k.height }, keys });
        const rand = rng(5 + seed);
        for (const key of keys) {
          const c = keyCenter(key);
          const ps = Array.from({ length: 15 }, () => predictCalibrated(r.calibration, simulateFeatures(c, noisy.base, vp, { ...noisy.opts, rand }))).filter((p): p is { x: number; y: number } => p !== null);
          const mx = ps.map((p) => p.x).sort((a, b) => a - b)[7];
          const my = ps.map((p) => p.y).sort((a, b) => a - b)[7];
          if (Math.abs(mx - c.x) <= key.w / 2 && Math.abs(my - c.y) <= key.h / 2) hits++;
        }
      }
      FIT_OPTIONS.aggregate = true;
      return hits;
    };
    const perFrame = run(false);
    const aggregated = run(true);
    expect(aggregated).toBeGreaterThan(perFrame);
  });
});

describe('Engine A/B chosen on the validation keys, not on corner extrapolation', () => {
  const vp = { width: 1440, height: 900 };
  const aspect = vp.width / vp.height;
  const subject = { base: NEUTRAL_HEAD, opts: { noisePx: 0.6, irisNoisePx: 0.9, lidDrag: 0.6 } };
  const ray = (t: { x: number; y: number }, noiseDeg: number, rand: () => number): [number, number, number] => {
    const n = () => (rand() - 0.5) * 2 * (noiseDeg * Math.PI) / 180;
    const ax = Math.atan2((t.x - 0.5) * 34, 60) + n();
    const ay = Math.atan2(-(t.y * 21 + 1), 60) + n();
    return [Math.sin(ax), Math.sin(ay), -Math.cos(ax) * Math.cos(ay)];
  };
  const withRay = (f: FrameFeatures, t: { x: number; y: number }, noiseDeg: number, rand: () => number): FrameFeatures => ({ ...f, appearance: { gaze: ray(t, noiseDeg, rand), variant: 0, quality: 1, ms: 4 } });

  function setup(appNoiseDeg: number) {
    const keys = keyboardKeysN(vp, 'v5');
    const k = keyboardRects(vp).find((r) => r.id === 'kb-char-113')!;
    const cal = simulateCalibration('keyboard', vp, subject, rng(31), { saccadeMs: 200, keySize: { w: k.width, h: k.height }, keys }).calibration;
    const rand = rng(32);
    const train: TrainingSample[] = [];
    for (const key of keys.filter((_, i) => i % 3 === 0))
      for (let i = 0; i < 12; i++) {
        const t = keyCenter(key);
        train.push({ features: withRay(simulateFeatures(t, NEUTRAL_HEAD, vp, { rand, ...subject.opts }), t, appNoiseDeg, rand), target: t, fold: targetKey(t), group: targetKey(t) });
      }
    const appModel = fitGazeModel(train, 'both', { aspect, families: ['app'] })!;
    cal.alternatives = { landmark: cal.models.both, appearance: appModel };
    const check = keys.filter((_, i) => i % 3 === 1).slice(0, 6);
    const records = check.map((key) => {
      const t = keyCenter(key);
      const frames = Array.from({ length: 15 }, () => withRay(simulateFeatures(t, NEUTRAL_HEAD, vp, { rand, ...subject.opts }), t, appNoiseDeg, rand));
      return { step: { ...cal.models.both!, target: t, session: 'neutral', key } as never, predictions: [], frames };
    });
    return { cal, records };
  }

  it('switches to engine B when its rays are clearly more accurate on the check keys', () => {
    const { cal, records } = setup(0.2);
    chooseEngineOnKeys(cal, records, vp);
    expect(cal.engines!.chosen).toBe('appearance');
    expect(cal.engines!.validationPx!.appearance!).toBeLessThan(cal.engines!.validationPx!.landmark! * ENGINE_B_MARGIN);
    expect(cal.engines!.validationPx!.keys).toBe(6);
    expect(isAppearance(cal.models.both!.kind)).toBe(true);
    expect(cal.models.bothFallback).toBe(cal.alternatives!.landmark); // frames without B output fall back to A
  });

  it('keeps engine A when B is noisier on the check keys', () => {
    const { cal, records } = setup(9);
    chooseEngineOnKeys(cal, records, vp);
    expect(cal.engines!.chosen).toBe('landmark');
    expect(isAppearance(cal.models.both!.kind)).toBe(false);
  });
});
