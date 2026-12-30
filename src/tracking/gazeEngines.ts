/**
 * Modular gaze-estimation engines (V4 spec §3). All run locally in the browser.
 *
 *   A  mediapipe   EyeChat's own pipeline: MediaPipe Face Landmarker features →
 *                  personal geometric / regression model (default).
 *   B  webgazer    WebGazer 3.x (ridge regression on eye patches), OPTIONAL.
 *                  Licence: GPL-3.0-or-later (LGPL for small companies) — it is
 *                  therefore NOT bundled. `npm run setup-webgazer` copies a
 *                  locally installed copy into public/vendor/webgazer/; the lab
 *                  loads it only if present.
 *   C  appearance  Appearance-based CNNs (iTracker, MobileGaze, L2CS-Net) were
 *                  evaluated and NOT integrated: their released weights are
 *                  trained on GazeCapture / Gaze360 / MPIIFaceGaze, whose
 *                  licences are research-only or non-commercial. See README.
 *
 * Engines are compared on the same person, session and held-out keys in the
 * Gaze Lab; one is kept only if it has the lower measured validation error,
 * and engines are combined only if the combination measures better.
 */
import type { Point2 } from '../utils/gazeEstimator';

export type GazeEngineId = 'mediapipe' | 'webgazer' | 'appearance';

export interface GazeEngineInfo {
  id: GazeEngineId;
  label: string;
  licence: string;
  bundled: boolean;
}

export const ENGINE_INFO: Record<GazeEngineId, GazeEngineInfo> = {
  mediapipe: { id: 'mediapipe', label: 'A · MediaPipe + personal model', licence: 'Apache-2.0 (MediaPipe) + this project', bundled: true },
  webgazer: { id: 'webgazer', label: 'B · WebGazer (optional)', licence: 'GPL-3.0-or-later — not bundled', bundled: false },
  appearance: { id: 'appearance', label: 'C · Appearance CNN', licence: 'Not integrated: model weights are research/non-commercial only', bundled: false },
};

/** A gaze engine that can be calibrated with screen points and queried for predictions (CSS viewport px). */
export interface GazeEngine {
  readonly info: GazeEngineInfo;
  /** Starts the engine (loads code/models, opens the camera if it needs its own stream). */
  start(): Promise<void>;
  /** Teach the engine that the user is looking at p right now (engines that self-calibrate). */
  addCalibrationPoint(p: Point2): void;
  /** Latest prediction, or null. */
  predict(): Point2 | null;
  /** Forget learned calibration data. */
  clearCalibration(): void;
  stop(): void;
}

// ---------------------------------------------------------------------------
// Engine B: WebGazer, loaded from /vendor/webgazer/webgazer.js only if installed
// ---------------------------------------------------------------------------

interface WebGazerApi {
  setRegression(r: string): WebGazerApi;
  saveDataAcrossSessions(b: boolean): WebGazerApi;
  showVideoPreview(b: boolean): WebGazerApi;
  showPredictionPoints(b: boolean): WebGazerApi;
  showFaceOverlay(b: boolean): WebGazerApi;
  showFaceFeedbackBox(b: boolean): WebGazerApi;
  applyKalmanFilter(b: boolean): WebGazerApi;
  removeMouseEventListeners(): WebGazerApi;
  begin(): Promise<WebGazerApi>;
  end(): WebGazerApi;
  pause(): WebGazerApi;
  recordScreenPosition(x: number, y: number, type?: string): WebGazerApi;
  getCurrentPrediction(): Promise<{ x: number; y: number } | null>;
  clearData(): void;
  params: Record<string, unknown>;
}

declare global {
  interface Window {
    webgazer?: WebGazerApi;
  }
}

export const WEBGAZER_URL = `${import.meta.env.BASE_URL}vendor/webgazer/webgazer.js`;

/** True if the optional WebGazer files were installed locally (npm run setup-webgazer). */
export async function webgazerInstalled(): Promise<boolean> {
  try {
    const r = await fetch(WEBGAZER_URL, { method: 'HEAD', cache: 'no-store' });
    return r.ok && (r.headers.get('content-type') ?? '').includes('javascript');
  } catch {
    return false;
  }
}

function loadScript(src: string): Promise<void> {
  return new Promise((resolve, reject) => {
    if (document.querySelector(`script[data-engine="webgazer"]`)) return resolve();
    const s = document.createElement('script');
    s.src = src;
    s.async = true;
    s.dataset.engine = 'webgazer';
    s.onload = () => resolve();
    s.onerror = () => reject(new Error('WebGazer could not be loaded.'));
    document.head.appendChild(s);
  });
}

export class WebGazerEngine implements GazeEngine {
  readonly info = ENGINE_INFO.webgazer;
  private wg: WebGazerApi | null = null;
  private last: Point2 | null = null;
  private timer = 0;

  async start() {
    if (!(await webgazerInstalled())) throw new Error('WebGazer is not installed. Run `npm run setup-webgazer` (GPL-3.0) to enable it.');
    await loadScript(WEBGAZER_URL);
    const wg = window.webgazer;
    if (!wg) throw new Error('WebGazer did not initialise.');
    // Local only: no persistence, no on-page UI, no mouse-click training.
    wg.params.faceMeshSolutionPath = `${import.meta.env.BASE_URL}vendor/webgazer/mediapipe/face_mesh`;
    wg.saveDataAcrossSessions(false).showVideoPreview(false).showPredictionPoints(false).showFaceOverlay(false).showFaceFeedbackBox(false);
    wg.setRegression('ridge').applyKalmanFilter(true);
    await wg.begin();
    wg.removeMouseEventListeners();
    this.wg = wg;
    // Poll predictions (WebGazer's listener API runs inside its own loop).
    const poll = async () => {
      const p = await wg.getCurrentPrediction().catch(() => null);
      this.last = p && Number.isFinite(p.x) && Number.isFinite(p.y) ? { x: p.x, y: p.y } : null;
    };
    this.timer = window.setInterval(() => void poll(), 33);
  }

  addCalibrationPoint(p: Point2) {
    this.wg?.recordScreenPosition(p.x, p.y, 'click');
  }

  predict() {
    return this.last;
  }

  clearCalibration() {
    this.wg?.clearData();
  }

  stop() {
    window.clearInterval(this.timer);
    try {
      this.wg?.end();
    } catch {
      /* already stopped */
    }
    document.getElementById('webgazerVideoContainer')?.remove();
    this.wg = null;
    this.last = null;
  }
}

/** Engine A adapter: exposes the running EyeChat pipeline's raw gaze through the same interface. */
export class MediaPipeEngine implements GazeEngine {
  readonly info = ENGINE_INFO.mediapipe;
  constructor(private latest: () => Point2 | null) {}
  async start() {}
  addCalibrationPoint() {
    /* calibrated by EyeChat's own calibration */
  }
  predict() {
    return this.latest();
  }
  clearCalibration() {}
  stop() {}
}
