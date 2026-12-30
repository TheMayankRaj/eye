/**
 * Geometric gaze-ray features — the head-aware input of the V3 gaze model.
 *
 * For each eye:
 *   1. The eye-in-head rotation is estimated from the eye-local iris position
 *      (already de-rotated into the head frame by eyeFeatureExtractor):
 *          θx = k  · (h − 0.5)      θy = kv · v
 *      k / kv are personal gains (radians per eye-width of iris travel). The
 *      anatomical prior is eye width ÷ effective eyeball radius ≈ 2.5; the
 *      calibration chooses the value that best explains the user's data
 *      (cross-validated, see gazeRegression.ts).
 *   2. That head-frame direction is rotated back into the camera frame with the
 *      SAME rotation used for de-rotation, so head rotation is accounted for by
 *      geometry instead of by learned (or arbitrary) correction terms.
 *   3. The eye's 3D position comes from its image position and the measured
 *      eye span (distance scale), so sideways and forward/backward movement
 *      move the ray origin physically.
 *   4. The ray is intersected with the camera plane (≈ the screen plane for a
 *      camera mounted in the screen bezel). The result, in centimetres, is
 *      mapped to the screen by a small regularised affine model fitted at
 *      calibration; that model absorbs the unknown screen size/offset, camera
 *      focal length and the visual-axis offset (kappa).
 *
 * Assumptions (documented, partly absorbed by calibration): camera in the screen
 * plane, typical eye span, typical webcam field of view. Errors in these mainly
 * scale how strongly translation is compensated; they do not affect accuracy
 * at the calibrated position.
 */
import type { Point2 } from '../utils/gazeEstimator';
import type { EyeFeatures, FrameFeatures } from './eyeFeatureExtractor';

/** Typical distance between the eye-corner midpoints (cm). */
export const EYE_SPAN_CM = 6.0;
/** Assumed focal length as a fraction of image width (≈ 60–65° horizontal field of view). */
export const FOCAL_FRACTION = 0.85;
/** Anatomical prior for the eye-rotation gain (radians per eye width of iris travel). */
export const PRIOR_GAIN = 2.5;

export interface GeoParams {
  /** Horizontal gain (rad per unit h). */
  k: number;
  /** Vertical gain (rad per eye width of vertical iris offset). */
  kv: number;
}

export const PRIOR_GEO: GeoParams = { k: PRIOR_GAIN, kv: PRIOR_GAIN };

/** Distance from the camera (cm) implied by the measured eye span. */
export function cameraDistanceCm(f: FrameFeatures): number | null {
  if (!(f.eyeSpanPx > 1) || !(f.videoWidth > 0)) return null;
  return (FOCAL_FRACTION * f.videoWidth * EYE_SPAN_CM) / f.eyeSpanPx;
}

/**
 * Intersection of one eye's gaze ray with the camera plane, in cm
 * (camera frame: x = image right, y = image down). Null if the ray does not
 * point toward the camera plane.
 */
export function eyeRayPoint(f: FrameFeatures, e: EyeFeatures, p: GeoParams): Point2 | null {
  const D = cameraDistanceCm(f);
  if (D === null) return null;
  const cmPerPx = EYE_SPAN_CM / f.eyeSpanPx;
  const ex = (e.eyeCenter.x - 0.5) * f.videoWidth * cmPerPx;
  const ey = (e.eyeCenter.y - 0.5) * f.videoHeight * cmPerPx;

  const sx = Math.sin(p.k * (e.h - 0.5));
  const sy = Math.sin(p.kv * e.v);
  // Head frame: x right, y down, z away from the camera → looking toward the camera is −z.
  const sz = -Math.sqrt(Math.max(1 - sx * sx - sy * sy, 0.05));
  // Head frame → landmark/camera frame: the inverse (transpose) of the de-rotation.
  const Q = f.toHead;
  const dx = Q[0] * sx + Q[3] * sy + Q[6] * sz;
  const dy = Q[1] * sx + Q[4] * sy + Q[7] * sz;
  const dz = Q[2] * sx + Q[5] * sy + Q[8] * sz;
  if (dz > -0.2) return null;
  const s = D / -dz;
  const x = ex + s * dx;
  const y = ey + s * dy;
  return Number.isFinite(x) && Number.isFinite(y) ? { x, y } : null;
}

export type GeoEyeSet = 'both' | 'left' | 'right';

/**
 * Model inputs for an eye set: [rayX, rayY, openness] (cm, cm, ratio).
 * 'both' averages the two eyes' ray points (both must be present).
 */
export function geoFeatures(f: FrameFeatures, eyeSet: GeoEyeSet, p: GeoParams): number[] | null {
  const eyes = eyeSet === 'both' ? [f.left, f.right] : eyeSet === 'left' ? [f.left] : [f.right];
  let x = 0;
  let y = 0;
  let o = 0;
  for (const e of eyes) {
    if (!e) return null;
    const r = eyeRayPoint(f, e, p);
    if (!r) return null;
    x += r.x / eyes.length;
    y += r.y / eyes.length;
    o += e.openness / eyes.length;
  }
  return [x, y, o];
}
