/**
 * Gaze feature extraction from MediaPipe Face Landmarker output.
 *
 * Pure functions only: no DOM, no React, no MediaPipe runtime. This keeps the
 * maths testable and lets the same feature extractor be reused with other
 * landmark sources (e.g. inward-facing eye cameras on smart glasses).
 *
 * Landmark indices refer to the 478-point MediaPipe face mesh (468 face points
 * + 10 refined iris points). "Right"/"left" are the *subject's* eyes; in an
 * unmirrored camera image the subject's right eye appears on the image left.
 */

export interface Point2 {
  x: number;
  y: number;
}

export interface Landmark {
  x: number;
  y: number;
  z?: number;
}

/** Landmark indices for one eye. Corner A is image-left, corner B image-right. */
export interface EyeIndices {
  cornerA: number;
  cornerB: number;
  /** Upper/lower eyelid pairs used for the eye aspect ratio. */
  lids: Array<[number, number]>;
  /** Iris centre followed by four iris boundary points. */
  iris: [number, number, number, number, number];
}

export const RIGHT_EYE: EyeIndices = {
  cornerA: 33, // outer corner
  cornerB: 133, // inner corner
  lids: [
    [159, 145],
    [158, 153],
    [160, 144],
  ],
  iris: [468, 469, 470, 471, 472],
};

export const LEFT_EYE: EyeIndices = {
  cornerA: 362, // inner corner
  cornerB: 263, // outer corner
  lids: [
    [386, 374],
    [385, 380],
    [387, 373],
  ],
  iris: [473, 474, 475, 476, 477],
};

/** Head reference points used for an approximate head-pose estimate. */
export const HEAD = {
  noseTip: 1,
  faceLeft: 234, // image-left face edge
  faceRight: 454, // image-right face edge
  forehead: 10,
  chin: 152,
};

export const REQUIRED_LANDMARKS = 478;

export interface EyeMeasurement {
  /** Iris position along the corner-to-corner axis: 0 = corner A, 1 = corner B. */
  h: number;
  /** Signed perpendicular iris offset from the corner axis, in eye widths (+ = down). */
  v: number;
  /** Eye aspect ratio: mean lid gap divided by eye width. Small when closed. */
  openness: number;
  /** Eye width in aspect-corrected normalised image units. */
  width: number;
  irisCenter: Point2;
}

export interface GazeFeatures {
  /** Mean horizontal iris ratio of both eyes (≈0.5 when looking straight). */
  h: number;
  /** Mean vertical iris offset of both eyes. */
  v: number;
  /** Mean eye openness (EAR) of both eyes. */
  openness: number;
  /** Approximate head yaw, roughly −1 … 1. */
  yaw: number;
  /** Approximate head pitch, roughly −1 … 1. */
  pitch: number;
  /** Face centre in normalised image coordinates (0–1). */
  faceCenter: Point2;
  /** Inter-ocular distance as a fraction of image width (proxy for distance to camera). */
  faceScale: number;
  left: EyeMeasurement;
  right: EyeMeasurement;
}

const dist = (a: Point2, b: Point2) => Math.hypot(a.x - b.x, a.y - b.y);

/**
 * Measure one eye. `aspect` (image width / height) converts normalised
 * coordinates into a space where x and y have equal scale.
 */
export function measureEye(landmarks: Landmark[], eye: EyeIndices, aspect: number): EyeMeasurement | null {
  const p = (i: number): Point2 | null => {
    const l = landmarks[i];
    if (!l || !Number.isFinite(l.x) || !Number.isFinite(l.y)) return null;
    return { x: l.x * aspect, y: l.y };
  };

  const a = p(eye.cornerA);
  const b = p(eye.cornerB);
  const iris = p(eye.iris[0]);
  if (!a || !b || !iris) return null;

  const axis = { x: b.x - a.x, y: b.y - a.y };
  const width = Math.hypot(axis.x, axis.y);
  if (width < 1e-4) return null;

  // Projection of the iris onto the eye axis (horizontal ratio) and the
  // signed perpendicular offset (vertical). Using the eye's own axis makes
  // both values invariant to head roll and to distance from the camera.
  const rel = { x: iris.x - a.x, y: iris.y - a.y };
  const h = (rel.x * axis.x + rel.y * axis.y) / (width * width);
  // Perpendicular pointing "down" in image space for a level eye.
  const normal = { x: -axis.y / width, y: axis.x / width };
  const v = (rel.x * normal.x + rel.y * normal.y) / width;

  let gap = 0;
  let pairs = 0;
  for (const [top, bottom] of eye.lids) {
    const t = p(top);
    const btm = p(bottom);
    if (t && btm) {
      gap += dist(t, btm);
      pairs++;
    }
  }
  if (pairs === 0) return null;
  const openness = gap / pairs / width;

  return { h, v, openness, width, irisCenter: { x: iris.x / aspect, y: iris.y } };
}

/** Approximate head yaw/pitch from facial geometry (no 3D model required). */
export function estimateHeadPose(landmarks: Landmark[]): { yaw: number; pitch: number } | null {
  const nose = landmarks[HEAD.noseTip];
  const left = landmarks[HEAD.faceLeft];
  const right = landmarks[HEAD.faceRight];
  const top = landmarks[HEAD.forehead];
  const chin = landmarks[HEAD.chin];
  if (!nose || !left || !right || !top || !chin) return null;
  const faceW = right.x - left.x;
  const faceH = chin.y - top.y;
  if (Math.abs(faceW) < 1e-4 || Math.abs(faceH) < 1e-4) return null;
  return {
    yaw: ((nose.x - left.x) / faceW - 0.5) * 2,
    pitch: ((nose.y - top.y) / faceH - 0.5) * 2,
  };
}

/** Extract the complete gaze feature vector, or null if landmarks are unusable. */
export function extractGazeFeatures(landmarks: Landmark[] | null | undefined, aspect = 4 / 3): GazeFeatures | null {
  if (!landmarks || landmarks.length < REQUIRED_LANDMARKS) return null;
  const right = measureEye(landmarks, RIGHT_EYE, aspect);
  const left = measureEye(landmarks, LEFT_EYE, aspect);
  const pose = estimateHeadPose(landmarks);
  if (!right || !left || !pose) return null;

  // Reject physically implausible iris positions (landmark glitches).
  for (const eye of [left, right]) {
    if (eye.h < -0.3 || eye.h > 1.3 || Math.abs(eye.v) > 0.6) return null;
  }

  const rc = landmarks[RIGHT_EYE.iris[0]];
  const lc = landmarks[LEFT_EYE.iris[0]];
  const faceScale = Math.abs(lc.x - rc.x);

  let cx = 0;
  let cy = 0;
  for (const idx of [HEAD.faceLeft, HEAD.faceRight, HEAD.forehead, HEAD.chin]) {
    cx += landmarks[idx].x;
    cy += landmarks[idx].y;
  }

  return {
    h: (left.h + right.h) / 2,
    v: (left.v + right.v) / 2,
    openness: (left.openness + right.openness) / 2,
    yaw: pose.yaw,
    pitch: pose.pitch,
    faceCenter: { x: cx / 4, y: cy / 4 },
    faceScale,
    left,
    right,
  };
}

/** Default EAR threshold when no per-user baseline is known yet. */
export const DEFAULT_BLINK_THRESHOLD = 0.14;

/**
 * Blink / eye-closure test. With a calibrated baseline openness the threshold
 * adapts to the user's eye shape; looking down narrows the eyes a little, so
 * the ratio is deliberately conservative.
 */
export function isBlink(openness: number, baselineOpenness?: number | null): boolean {
  if (baselineOpenness && baselineOpenness > 0) {
    return openness < Math.max(0.08, baselineOpenness * 0.55);
  }
  return openness < DEFAULT_BLINK_THRESHOLD;
}

export type TrackingHint = 'low-light' | 'glare' | 'too-far' | 'too-close' | 'off-center' | 'head-turned';

/** Human-readable guidance for conditions that reduce accuracy. */
export const HINT_TEXT: Record<TrackingHint, string> = {
  'low-light': 'Lighting is dim — face a window or lamp so your eyes are evenly lit.',
  glare: 'Strong backlight or glare — avoid bright light directly behind you.',
  'too-far': 'Move a little closer to the camera (about 40–60 cm is ideal).',
  'too-close': 'Move slightly back from the camera.',
  'off-center': 'Centre your face in the camera view.',
  'head-turned': 'Face the screen directly; turn your eyes rather than your head.',
};

export function assessConditions(features: GazeFeatures | null, brightness: number | null): TrackingHint[] {
  const hints: TrackingHint[] = [];
  if (brightness !== null) {
    if (brightness < 55) hints.push('low-light');
    else if (brightness > 215) hints.push('glare');
  }
  if (features) {
    if (features.faceScale < 0.09) hints.push('too-far');
    else if (features.faceScale > 0.4) hints.push('too-close');
    const { x, y } = features.faceCenter;
    if (Math.abs(x - 0.5) > 0.22 || Math.abs(y - 0.5) > 0.25) hints.push('off-center');
    if (Math.abs(features.yaw) > 0.45) hints.push('head-turned');
  }
  return hints;
}
