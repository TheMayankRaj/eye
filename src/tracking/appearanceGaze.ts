/**
 * Engine B — appearance-based gaze estimation (V5 spec §3–§4), fully local.
 *
 * Model: Intel Open Model Zoo `gaze-estimation-adas-0002` (Apache-2.0), ONNX
 * conversion by PINTO0309, bundled in public/models/gaze-estimation-adas-0002/
 * with its LICENSE and NOTICE. Run with onnxruntime-web (WASM, single thread),
 * loaded lazily — the model costs nothing unless this engine is used.
 *
 * Preprocessing follows the Open Model Zoo gaze demo (gaze_estimator.cpp,
 * eye_state_estimator.cpp):
 *   - each eye crop is a square of side 1.8 × the eye-corner distance, centred
 *     on the corner midpoint (MediaPipe corners 33/133 and 362/263);
 *   - roll alignment is on: the crop is rotated so the eye line is horizontal,
 *     the model receives roll = 0, and the output vector is rotated back;
 *   - 60 × 60, BGR, raw 0–255, NCHW (normalisation is inside the model).
 *   Deviation: the demo resizes with bicubic interpolation; we sample
 *   bilinearly from the full-resolution frame (crops are ~1:1 scale at 720p).
 *
 * Eye assignment: `left_eye_image` = the SUBJECT's left eye (image-right in the
 * un-mirrored camera frame). On a frontal test portrait this gave a near-axial
 * gaze vector (0.02, 0.00, −1.00) where the swapped assignment gave (−0.12, …).
 *
 * The model outputs a gaze DIRECTION in camera space (x right, y up, z towards
 * the eyes, not unit length) — not a screen position. A personal ridge mapping
 * (family 'app' in gazeRegression.ts) turns it into screen coordinates, and
 * calibration keeps that mapping only if its held-out error is lower.
 *
 * Head-pose input convention: Intel's (yaw, pitch, roll in degrees) sign
 * convention could not be verified against MediaPipe without ground truth, so
 * calibration evaluates POSE_VARIANTS (round-robin, one inference per frame)
 * and keeps the variant with the lowest held-out error.
 */
import type { Landmark } from '../utils/gazeEstimator';

export const APPEARANCE_MODEL_URL = `${import.meta.env?.BASE_URL ?? '/'}models/gaze-estimation-adas-0002/model.onnx`;
export const ORT_WASM_PATH = `${import.meta.env?.BASE_URL ?? '/'}ort/`;
export const CROP = 60;
export const CROP_SCALE = 1.8;

/** MediaPipe Face Mesh eye corners (outer, inner) for the subject's eyes. */
export const EYE_CORNERS = { subjectRight: [33, 133] as const, subjectLeft: [362, 263] as const };

/** Head-pose input variants: [yaw sign, pitch sign] (0 = zero input). */
export const POSE_VARIANTS: ReadonlyArray<readonly [number, number]> = [
  [1, 1],
  [-1, 1],
  [1, -1],
  [-1, -1],
  [0, 0],
];

export interface AppearanceFeature {
  /** Unit gaze direction in camera space after undoing the roll alignment (x right, y up). */
  gaze: [number, number, number];
  /** Index into POSE_VARIANTS of the head-pose input used. */
  variant: number;
  /** Crop quality 0–1 (minimum over both eyes). */
  quality: number;
  /** Inference time (ms). */
  ms: number;
}

export interface EyeBox {
  cx: number;
  cy: number;
  /** Side of the square crop (px). */
  side: number;
}

export interface EyeBoxes {
  /** Subject's left eye (image right in the un-mirrored frame). */
  left: EyeBox;
  right: EyeBox;
  /** Eye-line angle in image coordinates (rad, y down; positive = clockwise on screen). */
  roll: number;
}

export interface PixelSource {
  data: Uint8ClampedArray;
  width: number;
  height: number;
}

function box(a: Landmark, b: Landmark, w: number, h: number): EyeBox {
  const ax = a.x * w;
  const ay = a.y * h;
  const bx = b.x * w;
  const by = b.y * h;
  return { cx: (ax + bx) / 2, cy: (ay + by) / 2, side: CROP_SCALE * Math.hypot(bx - ax, by - ay) };
}

/** Eye crop boxes in video pixels from MediaPipe landmarks (normalised to the video frame). */
export function eyeBoxes(lm: Landmark[] | null, width: number, height: number): EyeBoxes | null {
  if (!lm || lm.length < 468) return null;
  const right = box(lm[EYE_CORNERS.subjectRight[0]], lm[EYE_CORNERS.subjectRight[1]], width, height);
  const left = box(lm[EYE_CORNERS.subjectLeft[0]], lm[EYE_CORNERS.subjectLeft[1]], width, height);
  if (right.side < 8 || left.side < 8) return null;
  // Subject's right eye is on the image left: the eye line runs right-eye → left-eye.
  const roll = Math.atan2(left.cy - right.cy, left.cx - right.cx);
  return { left, right, roll };
}

/**
 * Sample a roll-aligned CROP × CROP eye image into `out` (BGR planes, 0–255)
 * starting at `offset`. `origin` is the position of `img` inside the frame.
 */
export function sampleCrop(img: PixelSource, b: EyeBox, roll: number, out: Float32Array, offset = 0, origin = { x: 0, y: 0 }) {
  const cos = Math.cos(roll);
  const sin = Math.sin(roll);
  const plane = CROP * CROP;
  const { data, width, height } = img;
  for (let v = 0; v < CROP; v++) {
    const ly = ((v + 0.5) / CROP - 0.5) * b.side;
    for (let u = 0; u < CROP; u++) {
      const lx = ((u + 0.5) / CROP - 0.5) * b.side;
      // Crop axes are the eye-line axes: rotate local coords by the roll into the frame.
      const sx = b.cx + lx * cos - ly * sin - origin.x - 0.5;
      const sy = b.cy + lx * sin + ly * cos - origin.y - 0.5;
      const x0 = Math.min(Math.max(Math.floor(sx), 0), width - 1);
      const y0 = Math.min(Math.max(Math.floor(sy), 0), height - 1);
      const x1 = Math.min(x0 + 1, width - 1);
      const y1 = Math.min(y0 + 1, height - 1);
      const fx = Math.min(Math.max(sx - x0, 0), 1);
      const fy = Math.min(Math.max(sy - y0, 0), 1);
      const i00 = (y0 * width + x0) * 4;
      const i10 = (y0 * width + x1) * 4;
      const i01 = (y1 * width + x0) * 4;
      const i11 = (y1 * width + x1) * 4;
      const o = v * CROP + u;
      for (let c = 0; c < 3; c++) {
        const val = (data[i00 + c] * (1 - fx) + data[i10 + c] * fx) * (1 - fy) + (data[i01 + c] * (1 - fx) + data[i11 + c] * fx) * fy;
        // RGBA → BGR planes.
        out[offset + (2 - c) * plane + o] = val;
      }
    }
  }
}

export interface CropQuality {
  /** 0–1 overall (0 = reject). */
  score: number;
  /** Mean absolute Laplacian of the luminance (sharpness). */
  sharpness: number;
  /** Luminance standard deviation (contrast). */
  contrast: number;
  /** Fraction of near-saturated pixels (specular reflections, e.g. on glasses). */
  glare: number;
  reason: string | null;
}

/** Thresholds for rejecting a crop (deliberately permissive: only clearly unusable crops). */
export const CROP_LIMITS = { minSharpness: 1.2, minContrast: 6, maxGlare: 0.12 };

/** Blur / occlusion / reflection checks on one BGR crop. */
export function cropQuality(crop: Float32Array, offset = 0): CropQuality {
  const plane = CROP * CROP;
  const lum = new Float32Array(plane);
  let sum = 0;
  let glare = 0;
  for (let i = 0; i < plane; i++) {
    const b = crop[offset + i];
    const g = crop[offset + plane + i];
    const r = crop[offset + 2 * plane + i];
    const y = 0.114 * b + 0.587 * g + 0.299 * r;
    lum[i] = y;
    sum += y;
    if (y > 245) glare++;
  }
  const mean = sum / plane;
  let varSum = 0;
  for (let i = 0; i < plane; i++) varSum += (lum[i] - mean) ** 2;
  const contrast = Math.sqrt(varSum / plane);
  let lap = 0;
  let n = 0;
  for (let y = 1; y < CROP - 1; y++)
    for (let x = 1; x < CROP - 1; x++) {
      const i = y * CROP + x;
      lap += Math.abs(4 * lum[i] - lum[i - 1] - lum[i + 1] - lum[i - CROP] - lum[i + CROP]);
      n++;
    }
  const sharpness = lap / n;
  const glareFrac = glare / plane;
  const L = CROP_LIMITS;
  const reason = contrast < L.minContrast ? 'low contrast / occluded' : sharpness < L.minSharpness ? 'blurred' : glareFrac > L.maxGlare ? 'reflection' : null;
  const score = reason ? 0 : Math.min(1, sharpness / (L.minSharpness * 4)) * Math.min(1, contrast / (L.minContrast * 3)) * (1 - glareFrac / L.maxGlare / 2);
  return { score, sharpness, contrast, glare: glareFrac, reason };
}

/** Undo the roll alignment and normalise: crop-frame (x right, y up) → camera frame. */
export function unrollGaze(v: ArrayLike<number>, roll: number): [number, number, number] {
  const c = Math.cos(roll);
  const s = Math.sin(roll);
  const x = v[0] * c + v[1] * s;
  const y = -v[0] * s + v[1] * c;
  const z = v[2];
  const n = Math.hypot(x, y, z) || 1;
  return [x / n, y / n, z / n];
}

/** Model head-pose input (degrees) for a variant; roll is 0 because crops are roll-aligned. */
export function headPoseInput(yawRad: number, pitchRad: number, variant: number): [number, number, number] {
  const [sy, sp] = POSE_VARIANTS[variant] ?? [0, 0];
  const deg = 180 / Math.PI;
  return [sy * yawRad * deg, sp * pitchRad * deg, 0];
}

// ---------------------------------------------------------------------------
// Runtime (browser only)
// ---------------------------------------------------------------------------

type Ort = typeof import('onnxruntime-web/wasm');
type Session = Awaited<ReturnType<Ort['InferenceSession']['create']>>;

export type AppearanceStatus = 'off' | 'loading' | 'ready' | 'error';

/**
 * Loads the model on demand and runs it on one video frame. One inference per
 * frame at most; calls made while one is running return null (never queued).
 */
export class AppearanceGazeEngine {
  status: AppearanceStatus = 'off';
  error: string | null = null;
  /** 'cycle' (calibration: round-robin over POSE_VARIANTS) or a fixed variant. */
  variantMode: 'cycle' | number = 'cycle';
  /** Measured inference statistics. */
  lastMs = 0;
  rejected: Record<string, number> = {};
  private ort: Ort | null = null;
  private session: Session | null = null;
  private loading: Promise<void> | null = null;
  private busy = false;
  private counter = 0;
  private canvas: HTMLCanvasElement | null = null;
  private input = new Float32Array(2 * 3 * CROP * CROP);

  load(): Promise<void> {
    if (this.session) return Promise.resolve();
    if (this.loading) return this.loading;
    this.status = 'loading';
    this.loading = (async () => {
      try {
        const ort = await import('onnxruntime-web/wasm');
        // Absolute URL (with origin): Vite's dev server rewrites root-relative dynamic
        // imports with '?import' and refuses to serve public/ files that way, which
        // made engine B fail to load under `npm run dev` (production was unaffected).
        ort.env.wasm.wasmPaths = new URL(ORT_WASM_PATH, location.href).href;
        ort.env.wasm.numThreads = 1;
        this.session = await ort.InferenceSession.create(APPEARANCE_MODEL_URL, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
        this.ort = ort;
        this.status = 'ready';
      } catch (e) {
        this.status = 'error';
        this.error = e instanceof Error ? e.message : String(e);
        this.loading = null;
        throw e;
      }
    })();
    return this.loading;
  }

  get ready() {
    return this.status === 'ready';
  }

  unload() {
    void this.session?.release();
    this.session = null;
    this.ort = null;
    this.loading = null;
    this.status = 'off';
  }

  /** Copy a region of the current video frame (CSS-independent: video pixels). */
  private grab(video: HTMLVideoElement, b: EyeBox): { img: PixelSource; origin: { x: number; y: number } } | null {
    const half = b.side * 0.75; // covers the rotated square
    const x = Math.max(0, Math.floor(b.cx - half));
    const y = Math.max(0, Math.floor(b.cy - half));
    const w = Math.min(video.videoWidth - x, Math.ceil(2 * half) + 2);
    const h = Math.min(video.videoHeight - y, Math.ceil(2 * half) + 2);
    if (w < 4 || h < 4) return null;
    this.canvas ??= document.createElement('canvas');
    const c = this.canvas;
    if (c.width < w) c.width = w;
    if (c.height < h) c.height = h;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    if (!ctx) return null;
    ctx.drawImage(video, x, y, w, h, 0, 0, w, h);
    const d = ctx.getImageData(0, 0, w, h);
    return { img: { data: d.data, width: w, height: h }, origin: { x, y } };
  }

  /**
   * Crop both eyes from the CURRENT video frame (synchronously, so it is the
   * same frame the landmarks came from) and run the model.
   */
  async infer(video: HTMLVideoElement, lm: Landmark[] | null, yaw: number, pitch: number): Promise<AppearanceFeature | null> {
    if (!this.session || !this.ort || this.busy) return null;
    const boxes = eyeBoxes(lm, video.videoWidth, video.videoHeight);
    if (!boxes) return null;
    const plane = 3 * CROP * CROP;
    const L = this.grab(video, boxes.left);
    if (!L) return null;
    sampleCrop(L.img, boxes.left, boxes.roll, this.input, 0, L.origin);
    const R = this.grab(video, boxes.right);
    if (!R) return null;
    sampleCrop(R.img, boxes.right, boxes.roll, this.input, plane, R.origin);
    const ql = cropQuality(this.input, 0);
    const qr = cropQuality(this.input, plane);
    const bad = ql.reason ?? qr.reason;
    if (bad) {
      this.rejected[bad] = (this.rejected[bad] ?? 0) + 1;
      return null;
    }
    const variant = this.variantMode === 'cycle' ? this.counter++ % POSE_VARIANTS.length : this.variantMode;
    const ort = this.ort;
    // Bind by name (the ONNX input order is not guaranteed).
    const named: Record<string, InstanceType<Ort['Tensor']>> = {};
    for (const name of this.session.inputNames) {
      if (name.includes('left')) named[name] = new ort.Tensor('float32', this.input.slice(0, plane), [1, 3, CROP, CROP]);
      else if (name.includes('right')) named[name] = new ort.Tensor('float32', this.input.slice(plane), [1, 3, CROP, CROP]);
      else named[name] = new ort.Tensor('float32', Float32Array.from(headPoseInput(yaw, pitch, variant)), [1, 3]);
    }
    this.busy = true;
    const t0 = performance.now();
    try {
      const out = await this.session.run(named);
      const v = out[this.session.outputNames[0]].data as Float32Array;
      this.lastMs = performance.now() - t0;
      if (!(Number.isFinite(v[0]) && Number.isFinite(v[1]) && Number.isFinite(v[2]))) return null;
      return { gaze: unrollGaze(v, boxes.roll), variant, quality: Math.min(ql.score, qr.score), ms: this.lastMs };
    } finally {
      this.busy = false;
    }
  }
}
