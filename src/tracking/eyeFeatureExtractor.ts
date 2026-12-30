/**
 * Per-eye gaze features in an eye-local, head-stabilised coordinate system.
 *
 * 1. Landmarks are converted to aspect-correct pixel units (x·W, y·H, z·W).
 * 2. They are rotated into the head frame using the head rotation, so head
 *    yaw/pitch/roll no longer distort the eye geometry (3D de-rotation).
 * 3. For each eye an eye-local frame is built from its two corners
 *    (x axis) and the head's vertical axis (y axis), scaled by eye width.
 *    The iris centre is expressed in that frame → h (0…1 across the eye) and
 *    v (eye widths below the corner line); eyelid landmarks give openness and
 *    an eyelid-relative vertical position.
 *
 * Each eye is measured independently so the two can be weighted by quality.
 */
import type { AppearanceFeature } from './appearanceGaze';
import { extractGazeFeatures, LEFT_EYE, RIGHT_EYE, type EyeIndices, type GazeFeatures, type Landmark, type Point2 } from '../utils/gazeEstimator';
import { landmarkToHeadRotation, mat3Mul, parseTransform, poseFromLandmarks, type HeadPose, type Mat3, type MatrixLike, type Vec3 } from './headPoseEstimator';

export interface EyeFeatures {
  /** Iris position along the corner axis (0 = image-left corner, 1 = image-right corner). */
  h: number;
  /** Iris offset perpendicular to the corner axis, in eye widths (+ = down). */
  v: number;
  /** Iris position between upper (0) and lower (1) eyelid. */
  lidV: number;
  /** Eyelid gap / eye width, measured in the head frame. */
  openness: number;
  /** Eye width in camera pixels (image space). */
  widthPx: number;
  /** Image-space width ÷ 3D width: ≈1 facing the camera, smaller when the eye is turned away. */
  foreshortening: number;
  /** Iris centre in normalised image coordinates (for overlays). */
  irisImage: Point2;
  /** Eye-corner midpoint in normalised image coordinates (eye position for the gaze-ray model). */
  eyeCenter: Point2;
}

export interface BlinkScores {
  left: number;
  right: number;
}

export interface FrameFeatures {
  left: EyeFeatures | null;
  right: EyeFeatures | null;
  pose: HeadPose;
  /** Inter-pupil distance as a fraction of image width. */
  faceScale: number;
  faceCenter: Point2;
  /** MediaPipe eyeBlink blendshape scores (subject's left/right), if available. */
  blink: BlendshapeBlink | null;
  /**
   * Distance between the two eye-corner midpoints in camera pixels, measured in
   * 3D (landmark z scaled like x), so it does not shrink when the head turns.
   * Used as the distance-to-camera scale of the gaze-ray model.
   */
  eyeSpanPx: number;
  /** Landmark-space → head-frame rotation used for de-rotation (row-major). */
  toHead: Mat3;
  videoWidth: number;
  videoHeight: number;
  /** V1 features computed from the same frame (legacy engine / benchmarking). */
  legacy: GazeFeatures | null;
  /** V5 engine B: appearance-model gaze direction for this frame, when the engine runs. */
  appearance?: AppearanceFeature | null;
}

export type BlendshapeBlink = BlinkScores;

const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const len = (a: Vec3) => Math.hypot(a[0], a[1], a[2]);
const scale = (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
const mid = (a: Vec3, b: Vec3): Vec3 => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];

/** Subject's right eye uses indices 33/133 (image-left), left eye 362/263 (image-right). */
export function measureEyeLocal(
  lm: Landmark[],
  eye: EyeIndices,
  toHead: (i: number) => Vec3 | null,
  W: number,
  H: number,
): EyeFeatures | null {
  const A = toHead(eye.cornerA);
  const B = toHead(eye.cornerB);
  const I = toHead(eye.iris[0]);
  if (!A || !B || !I) return null;

  const axis = sub(B, A);
  const width = len(axis);
  if (width < 1e-6) return null;
  const ex = scale(axis, 1 / width);
  // Head-frame "down" (y) made orthogonal to the eye axis.
  const down: Vec3 = [0, 1, 0];
  let ey = sub(down, scale(ex, dot(down, ex)));
  const eyLen = len(ey);
  if (eyLen < 1e-6) return null;
  ey = scale(ey, 1 / eyLen);

  const rel = sub(I, A);
  const h = dot(rel, ex) / width;
  const v = dot(sub(I, mid(A, B)), ey) / width;

  let upper: Vec3 = [0, 0, 0];
  let lower: Vec3 = [0, 0, 0];
  let n = 0;
  for (const [t, b] of eye.lids) {
    const T = toHead(t);
    const Bt = toHead(b);
    if (!T || !Bt) continue;
    upper = [upper[0] + T[0], upper[1] + T[1], upper[2] + T[2]];
    lower = [lower[0] + Bt[0], lower[1] + Bt[1], lower[2] + Bt[2]];
    n++;
  }
  if (n === 0) return null;
  upper = scale(upper, 1 / n);
  lower = scale(lower, 1 / n);
  const gap = dot(sub(lower, upper), ey);
  const openness = gap / width;
  const lidV = gap > 1e-6 ? dot(sub(I, upper), ey) / gap : 0.5;

  const a = lm[eye.cornerA];
  const b = lm[eye.cornerB];
  const widthPx = Math.hypot((b.x - a.x) * W, (b.y - a.y) * H);
  const iris = lm[eye.iris[0]];

  if (![h, v, openness, lidV].every(Number.isFinite)) return null;
  return {
    h,
    v,
    lidV,
    openness,
    widthPx,
    foreshortening: Math.min(widthPx / width, 1.2),
    irisImage: { x: iris.x, y: iris.y },
    eyeCenter: { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 },
  };
}

function blinkFromBlendshapes(
  blendshapes: Array<{ categoryName?: string; score: number }> | null | undefined,
): BlendshapeBlink | null {
  if (!blendshapes || blendshapes.length === 0) return null;
  let left = NaN;
  let right = NaN;
  for (const c of blendshapes) {
    if (c.categoryName === 'eyeBlinkLeft') left = c.score;
    else if (c.categoryName === 'eyeBlinkRight') right = c.score;
  }
  return Number.isFinite(left) || Number.isFinite(right) ? { left, right } : null;
}

export interface ExtractInput {
  landmarks: Landmark[] | null;
  matrix?: MatrixLike | null;
  blendshapes?: Array<{ categoryName?: string; score: number }> | null;
  videoWidth: number;
  videoHeight: number;
}

/** Full V2 feature extraction for one frame. Returns null if no usable face. */
export function extractFrameFeatures({ landmarks, matrix, blendshapes, videoWidth: W, videoHeight: H }: ExtractInput): FrameFeatures | null {
  if (!landmarks || landmarks.length < 478 || W <= 0 || H <= 0) return null;
  const aspect = W / H;
  const pose = parseTransform(matrix) ?? poseFromLandmarks(landmarks, aspect);
  if (!pose) return null;

  const Q = landmarkToHeadRotation(pose.R);
  // Face anchor: nose bridge between the eyes (stable, rigid region).
  const anchor = landmarks[168] ?? landmarks[6];
  const origin: Vec3 = [anchor.x * W, anchor.y * H, (anchor.z ?? 0) * W];
  const cache = new Map<number, Vec3 | null>();
  const toHead = (i: number): Vec3 | null => {
    if (cache.has(i)) return cache.get(i)!;
    const l = landmarks[i];
    const p: Vec3 | null =
      l && Number.isFinite(l.x) && Number.isFinite(l.y) ? mat3Mul(Q, [l.x * W - origin[0], l.y * H - origin[1], (l.z ?? 0) * W - origin[2]]) : null;
    cache.set(i, p);
    return p;
  };

  const plausible = (e: EyeFeatures | null) => (e && e.h > -0.2 && e.h < 1.2 && Math.abs(e.v) < 0.6 ? e : null);
  const right = plausible(measureEyeLocal(landmarks, RIGHT_EYE, toHead, W, H));
  const left = plausible(measureEyeLocal(landmarks, LEFT_EYE, toHead, W, H));

  const rc = landmarks[RIGHT_EYE.iris[0]];
  const lc = landmarks[LEFT_EYE.iris[0]];
  const faceScale = Math.hypot((lc.x - rc.x) * aspect, lc.y - rc.y) / aspect;
  // 3D span between the eye-corner midpoints (rotation invariant, camera px).
  const mids = [RIGHT_EYE, LEFT_EYE].map((e) => {
    const A = toHead(e.cornerA);
    const B = toHead(e.cornerB);
    return A && B ? mid(A, B) : null;
  });
  const eyeSpanPx = mids[0] && mids[1] ? len(sub(mids[1], mids[0])) : 0;
  let cx = 0;
  let cy = 0;
  for (const i of [234, 454, 10, 152]) {
    cx += landmarks[i].x / 4;
    cy += landmarks[i].y / 4;
  }

  return {
    left,
    right,
    pose,
    faceScale,
    faceCenter: { x: cx, y: cy },
    blink: blinkFromBlendshapes(blendshapes),
    eyeSpanPx,
    toHead: Q,
    videoWidth: W,
    videoHeight: H,
    legacy: extractGazeFeatures(landmarks, aspect),
  };
}
