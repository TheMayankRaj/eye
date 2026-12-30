/**
 * Physically-based synthetic face generator for tests and the offline benchmark.
 *
 * A rigid 3D head (cm, MediaPipe camera convention: +x image-right, +y up,
 * +z toward the viewer) is placed in front of a pinhole camera that sits just
 * above the top-centre of the screen. Each eyeball rotates so that its optical
 * axis passes through the on-screen target, then all points are projected to
 * normalised image landmarks (x, y in 0…1, z ≈ relative depth scaled like x),
 * and the head transform is emitted as a 4×4 matrix exactly like MediaPipe's
 * `facialTransformationMatrixes`.
 *
 * This is a geometric model, not real eye images: it tests that the maths is
 * consistent (head de-rotation, regression, fusion…) — it does NOT prove
 * real-world webcam accuracy.
 */
import type { KeyRectN } from '../src/calibration/keyboardCalibration';
import { rotationFromAngles, type Mat3, type Vec3 } from '../src/tracking/headPoseEstimator';
import { extractFrameFeatures, type ExtractInput, type FrameFeatures } from '../src/tracking/eyeFeatureExtractor';
import type { Landmark, Point2 } from '../src/utils/gazeEstimator';

export interface SimHead {
  /** Degrees. */
  yaw: number;
  pitch: number;
  roll: number;
  /** Centimetres, camera space (tz negative = in front of camera). */
  tx: number;
  ty: number;
  tz: number;
}

export const NEUTRAL_HEAD: SimHead = { yaw: 0, pitch: -6, roll: 0, tx: 0, ty: -8, tz: -55 };

export interface SimOptions {
  rand?: () => number;
  /** Gaussian landmark noise in camera pixels. */
  noisePx?: number;
  /** Extra noise on iris centres in camera pixels. */
  irisNoisePx?: number;
  /** Eyelid gap ÷ eye width for each eye (≈0.3 open, <0.1 closed). */
  opennessLeft?: number;
  opennessRight?: number;
  /** Per-eye angular bias (degrees) — models the visual/optical axis offset (kappa). */
  kappaLeft?: [number, number];
  kappaRight?: [number, number];
  /** Matrix storage order. MediaPipe uses column-major. */
  layout?: 'column' | 'row';
  /** Omit the matrix to exercise the landmark-based pose fallback. */
  noMatrix?: boolean;
  videoWidth?: number;
  videoHeight?: number;
  focalPx?: number;
  /** Physical screen width in cm (height follows the viewport aspect). */
  screenWidthCm?: number;
  /** Effective eyeball radius in cm (sets the person's true eye-rotation gain ≈ 3.0 / r). */
  eyeballRadius?: number;
  /**
   * Iris landmark pulled down by a closing eyelid (cm per unit of closure below
   * 0.3 openness) — models the well-known downward jump of webcam gaze during blinks.
   */
  lidDrag?: number;
  /**
   * Systematic, position-dependent estimation error: the eyes behave as if
   * looking at distort(target). Models effects the geometric model cannot
   * represent (e.g. iris partly hidden by the upper lid when looking down).
   */
  distort?: (target: Point2) => Point2;
}

export interface Viewport {
  width: number;
  height: number;
}

const DEG = Math.PI / 180;

const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const scale = (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
const normalize = (a: Vec3): Vec3 => scale(a, 1 / Math.hypot(a[0], a[1], a[2]));
const mul = (R: Mat3, v: Vec3): Vec3 => [
  R[0] * v[0] + R[1] * v[1] + R[2] * v[2],
  R[3] * v[0] + R[4] * v[1] + R[5] * v[2],
  R[6] * v[0] + R[7] * v[1] + R[8] * v[2],
];
const mulT = (R: Mat3, v: Vec3): Vec3 => [
  R[0] * v[0] + R[3] * v[1] + R[6] * v[2],
  R[1] * v[0] + R[4] * v[1] + R[7] * v[2],
  R[2] * v[0] + R[5] * v[1] + R[8] * v[2],
];

function gaussian(rand: () => number) {
  const u = Math.max(rand(), 1e-12);
  const v = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/** Rotate a unit direction by small yaw/pitch offsets (degrees). */
function biasDirection(d: Vec3, bias: [number, number] | undefined): Vec3 {
  if (!bias) return d;
  return normalize(mul(rotationFromAngles(bias[0] * DEG, bias[1] * DEG, 0), d));
}

const EYE_WIDTH = 3.0;
const EYE_Y = 3.2;
const EYEBALL_R = 1.2;

interface EyeSpec {
  outer: number;
  inner: number;
  lids: Array<[number, number]>;
  iris: number[];
  /** x of outer and inner corners in the head frame. */
  xOuter: number;
  xInner: number;
}

const RIGHT: EyeSpec = { outer: 33, inner: 133, lids: [[159, 145], [158, 153], [160, 144]], iris: [468, 469, 470, 471, 472], xOuter: -4.4, xInner: -1.4 };
const LEFT: EyeSpec = { outer: 263, inner: 362, lids: [[386, 374], [385, 380], [387, 373]], iris: [473, 474, 475, 476, 477], xOuter: 4.4, xInner: 1.4 };

/** Screen point (normalised viewport coordinates) → camera-space position in cm. */
export function screenToCamera(target: Point2, vp: Viewport, screenWidthCm = 34): Vec3 {
  const h = (screenWidthCm * vp.height) / vp.width;
  // The user faces the camera, so the screen's right edge is camera −x.
  return [-(target.x - 0.5) * screenWidthCm, -(1 + target.y * h), 0];
}

/** Generate MediaPipe-like landmarks + transform matrix for a subject looking at `target`. */
export function simulateFrame(target: Point2, head: SimHead, vp: Viewport, opts: SimOptions = {}): ExtractInput {
  const W = opts.videoWidth ?? 1280;
  const H = opts.videoHeight ?? 720;
  const f = opts.focalPx ?? 1000;
  const rand = opts.rand ?? Math.random;
  const R = rotationFromAngles(head.yaw * DEG, head.pitch * DEG, head.roll * DEG);
  const t: Vec3 = [head.tx, head.ty, head.tz];
  const T = screenToCamera(opts.distort ? opts.distort(target) : target, vp, opts.screenWidthCm);

  const pts = new Map<number, Vec3>();
  // Rigid face points (head frame).
  pts.set(168, [0, 3.4, 0.2]);
  pts.set(6, [0, 2.5, 0.8]);
  pts.set(1, [0, -0.5, 2.5]);
  pts.set(234, [-7, 1, -6]);
  pts.set(454, [7, 1, -6]);
  pts.set(10, [0, 9, -2]);
  pts.set(152, [0, -9, -1]);

  const irisPts = new Set<number>();
  const eye = (spec: EyeSpec, openness: number, kappa?: [number, number]) => {
    const z = -0.6;
    pts.set(spec.outer, [spec.xOuter, EYE_Y, z]);
    pts.set(spec.inner, [spec.xInner, EYE_Y, z]);
    const mx = (spec.xOuter + spec.xInner) / 2;
    const half = (openness * EYE_WIDTH) / 2;
    const offs = [0, 0.5, -0.5];
    spec.lids.forEach(([top, bottom], i) => {
      pts.set(top, [mx + offs[i], EYE_Y + half, -0.2]);
      pts.set(bottom, [mx + offs[i], EYE_Y - half, -0.2]);
    });
    const eyeR = opts.eyeballRadius ?? EYEBALL_R;
    const centre: Vec3 = [mx, EYE_Y, -0.6 - eyeR + 0.2];
    const world = add(mul(R, centre), t);
    const dirWorld = biasDirection(normalize(sub(T, world)), kappa);
    const g = mulT(R, dirWorld); // gaze direction in the head frame
    const drag = (opts.lidDrag ?? 0) * Math.max(0, 0.3 - openness) / 0.3;
    const iris = add(add(centre, scale(g, eyeR)), [0, -drag, 0]);
    pts.set(spec.iris[0], iris);
    const r = 0.55;
    pts.set(spec.iris[1], add(iris, [r, 0, 0]));
    pts.set(spec.iris[2], add(iris, [0, r, 0]));
    pts.set(spec.iris[3], add(iris, [-r, 0, 0]));
    pts.set(spec.iris[4], add(iris, [0, -r, 0]));
    spec.iris.forEach((i) => irisPts.add(i));
  };
  eye(RIGHT, opts.opennessRight ?? 0.3, opts.kappaRight);
  eye(LEFT, opts.opennessLeft ?? 0.3, opts.kappaLeft);

  const d0 = -head.tz;
  const project = (p: Vec3, noise: number): Landmark => {
    const P = add(mul(R, p), t);
    const d = -P[2];
    const u = W / 2 + (f * P[0]) / d + noise * gaussian(rand);
    const v = H / 2 - (f * P[1]) / d + noise * gaussian(rand);
    return { x: u / W, y: v / H, z: ((d - d0) * f) / d0 / W };
  };

  const filler = project([0, 0, -3], 0);
  const noisePx = opts.noisePx ?? 0;
  const irisNoise = Math.hypot(noisePx, opts.irisNoisePx ?? 0);
  const landmarks: Landmark[] = Array.from({ length: 478 }, (_, i) => {
    const p = pts.get(i);
    return p ? project(p, irisPts.has(i) ? irisNoise : noisePx) : { ...filler };
  });

  let matrix: ExtractInput['matrix'] = null;
  if (!opts.noMatrix) {
    const data = new Array<number>(16).fill(0);
    const set = (r: number, c: number, v: number) => {
      if ((opts.layout ?? 'column') === 'column') data[c * 4 + r] = v;
      else data[r * 4 + c] = v;
    };
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) set(r, c, R[r * 3 + c]);
    set(0, 3, t[0]);
    set(1, 3, t[1]);
    set(2, 3, t[2]);
    set(3, 3, 1);
    matrix = { rows: 4, columns: 4, data };
  }

  const blinkScore = (o: number) => Math.min(Math.max((0.28 - o) / 0.24, 0), 1);
  return {
    landmarks,
    matrix,
    blendshapes: [
      // MediaPipe blendshapes are named from the subject's perspective.
      { categoryName: 'eyeBlinkLeft', score: blinkScore(opts.opennessLeft ?? 0.3) },
      { categoryName: 'eyeBlinkRight', score: blinkScore(opts.opennessRight ?? 0.3) },
    ],
    videoWidth: W,
    videoHeight: H,
  };
}

export function simulateFeatures(target: Point2, head: SimHead, vp: Viewport, opts: SimOptions = {}): FrameFeatures {
  const f = extractFrameFeatures(simulateFrame(target, head, vp, opts));
  if (!f) throw new Error('synthetic frame produced no features');
  return f;
}

/** Head pose for frame `i` of a calibration/benchmark session. */
export function sessionHead(session: string, i: number, n: number, base: SimHead, rand: () => number): SimHead {
  const phase = (2 * Math.PI * i) / Math.max(n, 1);
  const jitter = () => (rand() - 0.5) * 0.6;
  const h = { ...base, yaw: base.yaw + jitter(), pitch: base.pitch + jitter(), roll: base.roll + jitter() * 0.5 };
  switch (session) {
    case 'yaw':
      return { ...h, yaw: base.yaw + 13 * Math.sin(phase) };
    case 'pitch':
      return { ...h, pitch: base.pitch + 9 * Math.sin(phase) };
    case 'translate':
      return { ...h, tx: base.tx + 5 * Math.sin(phase), tz: base.tz + 7 * Math.sin(phase * 0.5 + 0.7) };
    case 'circle':
      return { ...h, yaw: base.yaw + 9 * Math.sin(phase), pitch: base.pitch + 6 * Math.cos(phase) };
    default:
      return { ...h, tx: base.tx + jitter() * 0.4, tz: base.tz + jitter() * 0.6 };
  }
}

// ---------------------------------------------------------------------------
// Calibration / evaluation simulation
// ---------------------------------------------------------------------------
import { applyCorrection, type CalibrationMode, type CollectedSample, type GazeCalibration } from '../src/calibration/calibrationEngine';
import { CalibrationRunner, type RunnerResult } from '../src/calibration/calibrationRunner';
import { fuseGaze } from '../src/tracking/binocularFusion';
import { eyeQuality } from '../src/tracking/trackingConfidence';
import { predictGaze } from '../src/utils/calibration';

export interface SimSubject {
  base: SimHead;
  opts: SimOptions;
}

export interface SimCalibrationOptions {
  fps?: number;
  keyboard?: { x: number; y: number; w: number; h: number } | null;
  /** Time the eyes take to reach a new target (reaction + saccade); the old target is fixated meanwhile. */
  saccadeMs?: number;
  /** UI delay between steps (target animation) that the collector does not see. */
  keySize?: { w: number; h: number };
  /** Real key rectangles (normalised) for keyboard calibration. */
  keys?: KeyRectN[];
}

/**
 * Run a complete calibration (fit → validate → automatic refinement) through
 * the real CalibrationRunner at `fps`, with simulated frames. Returns the fitted
 * calibration plus the measured (simulated-clock) duration.
 */
export function simulateCalibration(
  mode: CalibrationMode,
  vp: Viewport,
  subject: SimSubject,
  rand: () => number,
  fpsOrOpts: number | SimCalibrationOptions = 30,
  keyboard: { x: number; y: number; w: number; h: number } | null = { x: 0.04, y: 0.55, w: 0.92, h: 0.4 },
): { calibration: GazeCalibration; samples: CollectedSample[]; result: RunnerResult; durationMs: number; frames: number; runner: CalibrationRunner } {
  const o: SimCalibrationOptions = typeof fpsOrOpts === 'number' ? { fps: fpsOrOpts, keyboard } : { keyboard, ...fpsOrOpts };
  const fps = o.fps ?? 30;
  const dt = 1000 / fps;
  const runner = new CalibrationRunner({ mode, keyboard: o.keyboard ?? null, viewport: vp, keySize: o.keySize ?? { w: 110, h: 90 }, keys: o.keys });
  let t = 0;
  let frames = 0;
  let stepStart = 0;
  let stepFrame = 0;
  let prevTarget = runner.step?.target ?? { x: 0.5, y: 0.5 };
  let curTarget = prevTarget;
  while (runner.phase !== 'done' && runner.phase !== 'failed') {
    if (runner.phase === 'fitting') {
      runner.fit();
      stepStart = t;
      stepFrame = 0;
      prevTarget = curTarget;
      curTarget = runner.step?.target ?? curTarget;
      continue;
    }
    const step = runner.step!;
    const sweep = Math.round((step.settleMs + step.collectMs) / dt);
    const looking = t - stepStart < (o.saccadeMs ?? 0) ? prevTarget : step.target;
    const head = sessionHead(step.session, stepFrame, sweep, subject.base, rand);
    const f = simulateFeatures(looking, head, vp, { ...subject.opts, rand });
    const u = runner.push(f, t);
    t += dt;
    frames++;
    stepFrame++;
    if (u.stepChanged) {
      stepStart = t;
      stepFrame = 0;
      prevTarget = step.target;
      curTarget = runner.step?.target ?? step.target;
    }
    if (frames > 20000) throw new Error('calibration simulation did not terminate');
  }
  if (!runner.result) throw new Error(`calibration failed: ${runner.failure}`);
  return { calibration: runner.result.calibration, samples: runner.samples, result: runner.result, durationMs: runner.result.durationMs, frames, runner };
}

/** Unfiltered V2 prediction (normalised) for one frame. */
export function predictV2(cal: GazeCalibration, f: FrameFeatures): Point2 | null {
  const ql = eyeQuality(f.left, cal.baselines.left, f.blink?.left ?? NaN);
  const qr = eyeQuality(f.right, cal.baselines.right, f.blink?.right ?? NaN);
  const r = fuseGaze(cal.models, f, ql.confidence, qr.confidence);
  return r.point ? applyCorrection(cal, r.point) : null;
}

/** Unfiltered V1 prediction (normalised) for one frame. */
export function predictV1(cal: GazeCalibration, f: FrameFeatures): Point2 | null {
  return cal.legacy && f.legacy ? predictGaze(cal.legacy, f.legacy) : null;
}

export const pxError = (p: Point2, t: Point2, vp: Viewport) => Math.hypot((p.x - t.x) * vp.width, (p.y - t.y) * vp.height);

export const EVAL_TARGETS: Point2[] = [
  { x: 0.2, y: 0.25 },
  { x: 0.5, y: 0.2 },
  { x: 0.8, y: 0.3 },
  { x: 0.3, y: 0.5 },
  { x: 0.7, y: 0.55 },
  { x: 0.15, y: 0.75 },
  { x: 0.45, y: 0.8 },
  { x: 0.85, y: 0.85 },
];

export type EvalCondition = 'neutral' | 'yaw' | 'pitch' | 'translate' | 'distance';

export function conditionHead(c: EvalCondition, base: SimHead, k: number): SimHead {
  const s = k % 2 === 0 ? 1 : -1;
  switch (c) {
    case 'yaw':
      return { ...base, yaw: base.yaw + 10 * s };
    case 'pitch':
      return { ...base, pitch: base.pitch + 7 * s };
    case 'translate':
      return { ...base, tx: base.tx + 4 * s };
    case 'distance':
      return { ...base, tz: base.tz + 6 * s };
    default:
      return base;
  }
}

/** Mean / median px error of raw (unfiltered) predictions over the evaluation grid. */
export function evaluate(
  cal: GazeCalibration,
  vp: Viewport,
  subject: SimSubject,
  condition: EvalCondition,
  predict: (cal: GazeCalibration, f: FrameFeatures) => Point2 | null,
  rand: () => number,
  framesPerTarget = 20,
) {
  const errs: number[] = [];
  let missing = 0;
  EVAL_TARGETS.forEach((t, k) => {
    const head = conditionHead(condition, subject.base, k);
    for (let i = 0; i < framesPerTarget; i++) {
      const f = simulateFeatures(t, sessionHead('neutral', i, framesPerTarget, head, rand), vp, { ...subject.opts, rand });
      const p = predict(cal, f);
      if (p) errs.push(pxError(p, t, vp));
      else missing++;
    }
  });
  const sorted = [...errs].sort((a, b) => a - b);
  return {
    mean: errs.reduce((a, b) => a + b, 0) / Math.max(errs.length, 1),
    median: sorted[sorted.length >> 1] ?? NaN,
    p90: sorted[Math.floor(sorted.length * 0.9)] ?? NaN,
    n: errs.length,
    missing,
  };
}
