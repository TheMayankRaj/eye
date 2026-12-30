/**
 * Head pose estimation from MediaPipe's facial transformation matrix.
 *
 * MediaPipe returns a 4×4 rigid transform that maps the canonical face model
 * (centimetres, head frame) into camera space. Camera space is right-handed:
 * +x right, +y up, +z towards the viewer (the camera looks down −z), so a face
 * in front of the camera has a negative z translation.
 *
 * The JS API exposes the matrix as a flat array. We do NOT assume its layout:
 * `parseTransform` detects column- vs row-major storage from where the
 * homogeneous row [0 0 0 1] sits, then validates that the 3×3 block is a
 * proper rotation (orthonormal, det ≈ +1) after removing any uniform scale.
 *
 * Euler-style angles are derived from the rotated axes, which avoids
 * rotation-order ambiguity:
 *   yaw   = atan2(f.x, f.z)          (face normal f = R·[0,0,1])
 *   pitch = atan2(f.y, |f.xz|)       (+ = looking up)
 *   roll  = atan2(-u.x, u.y)         (up vector u = R·[0,1,0])
 */
import type { Landmark } from '../utils/gazeEstimator';

export type Mat3 = [number, number, number, number, number, number, number, number, number]; // row-major
export type Vec3 = [number, number, number];

export interface HeadPose {
  /** Radians. Positive yaw = face turned toward camera +x. */
  yaw: number;
  pitch: number;
  roll: number;
  /** Translation in camera space (cm when from the matrix). */
  tx: number;
  ty: number;
  tz: number;
  /** Rotation (row-major) in camera space. */
  R: Mat3;
  source: 'matrix' | 'landmarks';
}

export interface MatrixLike {
  rows?: number;
  columns?: number;
  data: ArrayLike<number>;
}

export const mat3Mul = (A: Mat3, v: Vec3): Vec3 => [
  A[0] * v[0] + A[1] * v[1] + A[2] * v[2],
  A[3] * v[0] + A[4] * v[1] + A[5] * v[2],
  A[6] * v[0] + A[7] * v[1] + A[8] * v[2],
];

export const mat3T = (A: Mat3): Mat3 => [A[0], A[3], A[6], A[1], A[4], A[7], A[2], A[5], A[8]];

export const det3 = (A: Mat3) =>
  A[0] * (A[4] * A[8] - A[5] * A[7]) - A[1] * (A[3] * A[8] - A[5] * A[6]) + A[2] * (A[3] * A[7] - A[4] * A[6]);

const norm = (v: Vec3) => Math.hypot(v[0], v[1], v[2]);
const normalize = (v: Vec3): Vec3 => {
  const n = norm(v) || 1;
  return [v[0] / n, v[1] / n, v[2] / n];
};
const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** Max deviation of RᵀR from identity. */
export function orthonormalityError(R: Mat3): number {
  const RtR = [0, 1, 2].flatMap((i) => [0, 1, 2].map((j) => R[i] * R[j] + R[3 + i] * R[3 + j] + R[6 + i] * R[6 + j]));
  return Math.max(...RtR.map((v, k) => Math.abs(v - (k % 4 === 0 ? 1 : 0))));
}

export function anglesFromRotation(R: Mat3): { yaw: number; pitch: number; roll: number } {
  const f: Vec3 = [R[2], R[5], R[8]]; // third column
  const u: Vec3 = [R[1], R[4], R[7]]; // second column
  return {
    yaw: Math.atan2(f[0], f[2]),
    pitch: Math.atan2(f[1], Math.hypot(f[0], f[2])),
    roll: Math.atan2(-u[0], u[1]),
  };
}

/** Rotation from yaw (about y), pitch (about x, + = up) and roll (about z): R = Ry·Rx·Rz. */
export function rotationFromAngles(yaw: number, pitch: number, roll: number): Mat3 {
  const [cy, sy] = [Math.cos(yaw), Math.sin(yaw)];
  const [cp, sp] = [Math.cos(-pitch), Math.sin(-pitch)];
  const [cr, sr] = [Math.cos(roll), Math.sin(roll)];
  const Ry: Mat3 = [cy, 0, sy, 0, 1, 0, -sy, 0, cy];
  const Rx: Mat3 = [1, 0, 0, 0, cp, -sp, 0, sp, cp];
  const Rz: Mat3 = [cr, -sr, 0, sr, cr, 0, 0, 0, 1];
  const mul = (A: Mat3, B: Mat3): Mat3 =>
    [0, 1, 2].flatMap((i) => [0, 1, 2].map((j) => A[i * 3] * B[j] + A[i * 3 + 1] * B[3 + j] + A[i * 3 + 2] * B[6 + j])) as Mat3;
  return mul(Ry, mul(Rx, Rz));
}

/**
 * Parse and validate a MediaPipe facial transformation matrix.
 * Returns null if the layout cannot be determined or it is not a rigid transform.
 */
export function parseTransform(m: MatrixLike | null | undefined): HeadPose | null {
  if (!m || !m.data || m.data.length !== 16) return null;
  const d = Array.from(m.data);
  if (!d.every(Number.isFinite)) return null;

  // Column-major: d[3], d[7], d[11] = 0 and translation in d[12..14].
  // Row-major:    d[12], d[13], d[14] = 0 and translation in d[3], d[7], d[11].
  const colMajorScore = Math.abs(d[3]) + Math.abs(d[7]) + Math.abs(d[11]);
  const rowMajorScore = Math.abs(d[12]) + Math.abs(d[13]) + Math.abs(d[14]);
  const columnMajor = colMajorScore <= rowMajorScore;
  const at = (r: number, c: number) => (columnMajor ? d[c * 4 + r] : d[r * 4 + c]);
  if (Math.abs(at(3, 3) - 1) > 1e-3 || Math.min(colMajorScore, rowMajorScore) > 1e-3) return null;

  let R: Mat3 = [at(0, 0), at(0, 1), at(0, 2), at(1, 0), at(1, 1), at(1, 2), at(2, 0), at(2, 1), at(2, 2)];
  // Remove a uniform scale if the solver included one.
  const s = Math.cbrt(Math.abs(det3(R)));
  if (!(s > 1e-6)) return null;
  R = R.map((v) => v / s) as Mat3;
  if (orthonormalityError(R) > 0.05 || det3(R) < 0.9) return null;

  const tx = at(0, 3);
  const ty = at(1, 3);
  const tz = at(2, 3);
  if (!(tz < 0)) return null; // face must be in front of the camera

  return { ...anglesFromRotation(R), tx, ty, tz, R, source: 'matrix' };
}

/**
 * Fallback head pose from landmark geometry (used if the matrix is missing or
 * invalid). Builds an orthonormal face frame from aspect-corrected 3D landmarks
 * and converts it to the camera convention (+y up, +z toward viewer).
 */
export function poseFromLandmarks(lm: Landmark[], aspect: number): HeadPose | null {
  const P = (i: number): Vec3 | null => {
    const l = lm[i];
    // Landmark space: x right, y down, z away from camera → camera space: flip y and z.
    return l ? [l.x * aspect, -l.y, -(l.z ?? 0) * aspect] : null;
  };
  const left = P(234);
  const right = P(454);
  const top = P(10);
  const chin = P(152);
  if (!left || !right || !top || !chin) return null;
  const xAxis = normalize([right[0] - left[0], right[1] - left[1], right[2] - left[2]]);
  let yAxis: Vec3 = [top[0] - chin[0], top[1] - chin[1], top[2] - chin[2]];
  const k = dot(yAxis, xAxis);
  yAxis = normalize([yAxis[0] - k * xAxis[0], yAxis[1] - k * xAxis[1], yAxis[2] - k * xAxis[2]]);
  const zAxis = cross(xAxis, yAxis);
  const R: Mat3 = [xAxis[0], yAxis[0], zAxis[0], xAxis[1], yAxis[1], zAxis[1], xAxis[2], yAxis[2], zAxis[2]];
  const cx = (left[0] + right[0]) / 2;
  const cy = (top[1] + chin[1]) / 2;
  const width = norm([right[0] - left[0], right[1] - left[1], right[2] - left[2]]);
  // Pseudo-translation: centre offset and inverse face width as a distance proxy.
  return { ...anglesFromRotation(R), tx: cx - aspect / 2, ty: cy + 0.5, tz: -1 / Math.max(width, 1e-3), R, source: 'landmarks' };
}

/**
 * Rotation that takes landmark-space vectors (x right, y down, z away) into the
 * head frame, using the camera-space head rotation R: R_lm = C·R·C with C = diag(1,−1,−1).
 */
export function landmarkToHeadRotation(R: Mat3): Mat3 {
  const C = [1, -1, -1];
  const Rlm = R.map((v, k) => v * C[Math.floor(k / 3)] * C[k % 3]) as Mat3;
  return mat3T(Rlm);
}

export const RAD2DEG = 180 / Math.PI;
