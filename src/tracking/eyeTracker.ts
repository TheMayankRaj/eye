/**
 * EyeTracker — thin wrapper around MediaPipe Face Landmarker.
 *
 * Framework independent: give it a playing <video> element and subscribe to
 * TrackingFrame events. All inference runs locally in the browser (WASM +
 * WebGL/CPU); no frames ever leave the device.
 */
// Loaded on demand (code-split): the UI renders before the ~400 kB vision runtime arrives.
import type { AppearanceGazeEngine } from './appearanceGaze';
import type { FaceLandmarker } from '@mediapipe/tasks-vision';
const vision = () => import('@mediapipe/tasks-vision');
import type { GazeFeatures, Landmark } from '../utils/gazeEstimator';
import { extractFrameFeatures, type FrameFeatures } from './eyeFeatureExtractor';
import type { MatrixLike } from './headPoseEstimator';

const MP_VERSION = '1.3.0';
const LOCAL_WASM = `${import.meta.env.BASE_URL}mediapipe/wasm`;
const CDN_WASM = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}/wasm`;
const LOCAL_MODEL = `${import.meta.env.BASE_URL}models/face_landmarker.task`;
const CDN_MODEL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

export interface TrackingFrame {
  /** performance.now() timestamp of the processed video frame. */
  t: number;
  /** Camera capture time from requestVideoFrameCallback metadata when available (else = t). */
  captureT: number;
  faceDetected: boolean;
  landmarks: Landmark[] | null;
  /** V2 per-eye + head-pose features. */
  frame: FrameFeatures | null;
  /** V1 averaged features (legacy engine), same frame. */
  features: GazeFeatures | null;
  matrix: MatrixLike | null;
  /** Measured time spent inside detectForVideo for this frame (ms). */
  inferenceMs: number;
  /** Measured processed frames per second over the last second. */
  fps: number;
  /** Appearance-model (engine B) inference time for this frame (ms), if it ran. */
  appearanceMs: number | null;
  /** Mean luminance of the frame 0–255 (sampled periodically), or null. */
  brightness: number | null;
  videoWidth: number;
  videoHeight: number;
}

export type FrameListener = (frame: TrackingFrame) => void;

async function resolveWasm() {
  const { FilesetResolver } = await vision();
  try {
    const probe = await fetch(`${LOCAL_WASM}/vision_wasm_internal.js`, { method: 'HEAD' });
    if (probe.ok && !(probe.headers.get('content-type') ?? '').includes('text/html')) {
      return await FilesetResolver.forVisionTasks(LOCAL_WASM);
    }
  } catch {
    /* fall through to CDN */
  }
  return FilesetResolver.forVisionTasks(CDN_WASM);
}

async function modelPath(): Promise<string> {
  try {
    const probe = await fetch(LOCAL_MODEL, { method: 'HEAD' });
    const type = probe.headers.get('content-type') ?? '';
    if (probe.ok && !type.includes('text/html')) return LOCAL_MODEL;
  } catch {
    /* fall through to CDN */
  }
  return CDN_MODEL;
}

export class EyeTracker {
  private landmarker: FaceLandmarker | null = null;
  private loading: Promise<void> | null = null;
  private listeners = new Set<FrameListener>();
  private video: HTMLVideoElement | null = null;
  private running = false;
  private rafId = 0;
  private vfcId = 0;
  private lastVideoTime = -1;
  private lastTimestamp = 0;
  private frameCount = 0;
  private brightness: number | null = null;
  private probeCanvas: HTMLCanvasElement | null = null;
  private frameTimes: number[] = [];
  private captureTime: number | null = null;
  /** Optional V5 engine B, run on the same frame before it is emitted. */
  appearance: AppearanceGazeEngine | null = null;

  get ready() {
    return this.landmarker !== null;
  }

  /** Load the WASM runtime and model (GPU delegate first, CPU fallback). */
  init(): Promise<void> {
    if (this.landmarker) return Promise.resolve();
    if (this.loading) return this.loading;
    this.loading = (async () => {
      const [fileset, model, { FaceLandmarker }] = await Promise.all([resolveWasm(), modelPath(), vision()]);
      const base = {
        runningMode: 'VIDEO' as const,
        numFaces: 1,
        minFaceDetectionConfidence: 0.5,
        minFacePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
        outputFaceBlendshapes: true,
        outputFacialTransformationMatrixes: true,
      };
      try {
        this.landmarker = await FaceLandmarker.createFromOptions(fileset, {
          ...base,
          baseOptions: { modelAssetPath: model, delegate: 'GPU' },
        });
      } catch (gpuErr) {
        console.warn('[EyeChat] GPU delegate unavailable, using CPU', gpuErr);
        this.landmarker = await FaceLandmarker.createFromOptions(fileset, {
          ...base,
          baseOptions: { modelAssetPath: model, delegate: 'CPU' },
        });
      }
    })();
    this.loading.catch(() => {
      this.loading = null;
    });
    return this.loading;
  }

  subscribe(listener: FrameListener): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  start(video: HTMLVideoElement) {
    if (!this.landmarker) throw new Error('EyeTracker not initialised');
    this.stop();
    this.video = video;
    this.running = true;
    this.lastVideoTime = -1;
    this.schedule();
  }

  stop() {
    this.running = false;
    cancelAnimationFrame(this.rafId);
    if (this.video && this.vfcId && 'cancelVideoFrameCallback' in this.video) {
      this.video.cancelVideoFrameCallback(this.vfcId);
    }
    this.vfcId = 0;
    this.video = null;
  }

  dispose() {
    this.stop();
    this.listeners.clear();
    this.landmarker?.close();
    this.landmarker = null;
    this.loading = null;
  }

  private schedule() {
    if (!this.running || !this.video) return;
    const video = this.video;
    if ('requestVideoFrameCallback' in video) {
      this.vfcId = video.requestVideoFrameCallback((_now, meta) => {
        const m = meta as { captureTime?: number; presentationTime?: number };
        this.captureTime = Number.isFinite(m.captureTime) ? m.captureTime! : Number.isFinite(m.presentationTime) ? m.presentationTime! : null;
        this.tick();
      });
      // Safety net: requestVideoFrameCallback stalls if the video pauses.
      this.rafId = requestAnimationFrame(() => {
        if (video.paused || video.readyState < 2) this.tick();
      });
    } else {
      this.rafId = requestAnimationFrame(() => this.tick());
    }
  }

  private tick() {
    if (!this.running || !this.video || !this.landmarker) return;
    const video = this.video;
    cancelAnimationFrame(this.rafId);
    if ('cancelVideoFrameCallback' in video && this.vfcId) video.cancelVideoFrameCallback(this.vfcId);

    if (video.readyState >= 2 && video.videoWidth > 0 && video.currentTime !== this.lastVideoTime) {
      this.lastVideoTime = video.currentTime;
      // MediaPipe requires strictly increasing timestamps.
      const t = Math.max(performance.now(), this.lastTimestamp + 1);
      this.lastTimestamp = t;
      try {
        const t0 = performance.now();
        const result = this.landmarker.detectForVideo(video, t);
        const inferenceMs = performance.now() - t0;
        this.frameTimes.push(t);
        while (this.frameTimes.length && t - this.frameTimes[0] > 1000) this.frameTimes.shift();
        const landmarks = (result.faceLandmarks?.[0] as Landmark[] | undefined) ?? null;
        const matrix = (result.facialTransformationMatrixes?.[0] as MatrixLike | undefined) ?? null;
        const blendshapes = result.faceBlendshapes?.[0]?.categories ?? null;
        if (this.frameCount++ % 15 === 0) this.brightness = this.sampleBrightness(video);
        const frameFeatures = extractFrameFeatures({
          landmarks,
          matrix,
          blendshapes,
          videoWidth: video.videoWidth,
          videoHeight: video.videoHeight,
        });
        const cap = this.captureTime;
        this.captureTime = null;
        const frame: TrackingFrame = {
          t,
          captureT: cap !== null && cap <= t && t - cap < 1000 ? cap : t0,
          faceDetected: landmarks !== null,
          landmarks,
          frame: frameFeatures,
          features: frameFeatures?.legacy ?? null,
          matrix,
          inferenceMs,
          appearanceMs: null,
          fps: this.frameTimes.length,
          brightness: this.brightness,
          videoWidth: video.videoWidth,
          videoHeight: video.videoHeight,
        };
        const app = this.appearance;
        if (app?.ready && frameFeatures && landmarks) {
          // Engine B crops from this same frame synchronously, then the frame is
          // emitted once the model has answered (or skipped) — features stay in sync.
          app
            .infer(video, landmarks, frameFeatures.pose.yaw, frameFeatures.pose.pitch)
            .then((a) => {
              frameFeatures.appearance = a;
              frame.appearanceMs = a?.ms ?? null;
            })
            .catch(() => undefined)
            .finally(() => {
              this.emit(frame);
              this.schedule();
            });
          return;
        }
        this.emit(frame);
      } catch (err) {
        console.error('[EyeChat] Face landmark detection failed', err);
      }
    }
    this.schedule();
  }

  private emit(frame: TrackingFrame) {
    if (!this.running) return;
    this.listeners.forEach((l) => l(frame));
  }

  /** Average luminance of a tiny downscaled copy of the frame (lighting check). */
  private sampleBrightness(video: HTMLVideoElement): number | null {
    try {
      if (!this.probeCanvas) {
        this.probeCanvas = document.createElement('canvas');
        this.probeCanvas.width = 32;
        this.probeCanvas.height = 24;
      }
      const ctx = this.probeCanvas.getContext('2d', { willReadFrequently: true });
      if (!ctx) return null;
      ctx.drawImage(video, 0, 0, 32, 24);
      const { data } = ctx.getImageData(0, 0, 32, 24);
      let sum = 0;
      for (let i = 0; i < data.length; i += 4) sum += 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
      return sum / (data.length / 4);
    } catch {
      return null;
    }
  }
}
