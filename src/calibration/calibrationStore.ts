/**
 * Local persistence of the calibration, bound to a fingerprint of the setup
 * it was made in (window size, display scaling, screen, camera). A stored
 * calibration is only REUSED after a fresh quick validation succeeds; it is
 * discarded when the setup changed significantly or it is too old.
 * Stored only in this browser's LocalStorage — never uploaded.
 */
import type { GazeCalibration } from './calibrationEngine';

export interface SetupFingerprint {
  viewportW: number;
  viewportH: number;
  dpr: number;
  screenW: number;
  screenH: number;
  cameraId: string;
  videoW: number;
  videoH: number;
}

interface Stored {
  version: 3;
  savedAt: number;
  fingerprint: SetupFingerprint;
  calibration: GazeCalibration;
}

const KEY = 'eyechat.calibration.v3';
export const MAX_AGE_MS = 14 * 24 * 3600 * 1000;

export function currentFingerprint(camera: { deviceId?: string; width?: number; height?: number } | null): SetupFingerprint {
  return {
    viewportW: window.innerWidth,
    viewportH: window.innerHeight,
    dpr: window.devicePixelRatio || 1,
    screenW: window.screen?.width ?? 0,
    screenH: window.screen?.height ?? 0,
    cameraId: camera?.deviceId ?? '',
    videoW: camera?.width ?? 0,
    videoH: camera?.height ?? 0,
  };
}

/** Returns a reason the stored setup differs, or null if it matches. */
export function fingerprintMismatch(a: SetupFingerprint, b: SetupFingerprint): string | null {
  const rel = (x: number, y: number) => Math.abs(x - y) / Math.max(x, y, 1);
  if (a.cameraId && b.cameraId && a.cameraId !== b.cameraId) return 'a different camera is in use';
  if (a.videoW && b.videoW && (a.videoW !== b.videoW || a.videoH !== b.videoH)) return 'the camera resolution changed';
  if (Math.abs(a.dpr - b.dpr) > 0.01) return 'the display scaling changed';
  if (a.screenW !== b.screenW || a.screenH !== b.screenH) return 'a different screen is in use';
  if (rel(a.viewportW, b.viewportW) > 0.12 || rel(a.viewportH, b.viewportH) > 0.12) return 'the window size changed';
  return null;
}

export function saveCalibration(calibration: GazeCalibration, fingerprint: SetupFingerprint) {
  try {
    const s: Stored = { version: 3, savedAt: Date.now(), fingerprint, calibration };
    localStorage.setItem(KEY, JSON.stringify(s));
  } catch {
    /* storage unavailable — calibration simply is not remembered */
  }
}

export type LoadResult = { ok: true; calibration: GazeCalibration; ageMs: number } | { ok: false; reason: string } | null;

export function loadCalibration(fingerprint: SetupFingerprint, now = Date.now()): LoadResult {
  let s: Stored | null = null;
  try {
    const raw = localStorage.getItem(KEY);
    s = raw ? (JSON.parse(raw) as Stored) : null;
  } catch {
    return null;
  }
  if (!s || s.version !== 3 || !s.calibration?.models) return null;
  const age = now - s.savedAt;
  if (age > MAX_AGE_MS) return { ok: false, reason: 'the saved calibration is too old' };
  const mismatch = fingerprintMismatch(s.fingerprint, fingerprint);
  if (mismatch) return { ok: false, reason: mismatch };
  return { ok: true, calibration: s.calibration, ageMs: age };
}

export function clearCalibration() {
  try {
    localStorage.removeItem(KEY);
  } catch {
    /* ignore */
  }
}
