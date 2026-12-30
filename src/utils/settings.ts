/** User preferences persisted to LocalStorage (no personal data). */
import { DWELL_MAX_MS, DWELL_MIN_MS } from './dwell';
import { clamp } from './smoothing';

export type InteractionMode = 'eye' | 'mouse';
export type TrackingEngine = 'v5' | 'v4' | 'v3' | 'v2' | 'legacy';
export type FilterKind = 'kalman' | 'one-euro' | 'ema';
export type CameraResolution = '640x480' | '1280x720';
/** V5 gaze estimation: 'auto' also evaluates engine B (appearance CNN) at calibration and uses it only if it validates better. */
export type GazeEngineSetting = 'auto' | 'landmarks';
export type CalibrationModeSetting = 'keyboard' | 'fast' | 'precision';
export type PointerMode = 'visible' | 'auto-hide' | 'hidden';
export type PointerColor = 'mint' | 'white' | 'amber' | 'blue';

export const SETTINGS_VERSION = 5;

export interface Settings {
  settingsVersion: number;
  mode: InteractionMode;
  dwellMs: number;
  smoothing: number;
  cursorSize: number;
  keyboardScale: number;
  showCamera: boolean;
  debugOverlay: boolean;
  /** Developer: outline every gaze target's hit rectangle. */
  showHitboxes: boolean;
  showQuickPhrases: boolean;
  allowRepeat: boolean;
  speakPhrases: boolean;
  ttsVoiceURI: string;
  ttsRate: number;
  highContrast: boolean;
  reducedMotion: boolean;
  // ---- tracking ----
  engine: TrackingEngine;
  filter: FilterKind;
  kalmanNoisePx: number;
  oneEuroMinCutoff: number;
  oneEuroBeta: number;
  saccadeVelocity: number;
  fixationDispersion: number;
  minFixationMs: number;
  blinkGraceMs: number;
  adaptiveDwell: boolean;
  dwellFastMs: number;
  dwellNormalMs: number;
  dwellSlowMs: number;
  minConfidence: number;
  snapping: boolean;
  largeKeys: boolean;
  gazeEngine: GazeEngineSetting;
  wordPrediction: boolean;
  learnWords: boolean;
  hinglish: boolean;
  showDiagnostics: boolean;
  overlayGaze: boolean;
  overlayHeadAxes: boolean;
  cameraResolution: CameraResolution;
  calibrationMode: CalibrationModeSetting;
  rememberCalibration: boolean;
  pointerMode: PointerMode;
  pointerColor: PointerColor;
  selectionSound: boolean;
  /** Shows the developer tools (diagnostics, accuracy benchmark). */
  devMode: boolean;
}

export const DEFAULT_SETTINGS: Settings = {
  settingsVersion: SETTINGS_VERSION,
  mode: 'eye',
  dwellMs: 1000,
  smoothing: 0.7,
  cursorSize: 36,
  keyboardScale: 1,
  showCamera: false,
  debugOverlay: false,
  showHitboxes: false,
  showQuickPhrases: false,
  allowRepeat: false,
  speakPhrases: true,
  ttsVoiceURI: '',
  ttsRate: 1,
  highContrast: false,
  reducedMotion: false,
  engine: 'v5',
  filter: 'kalman',
  kalmanNoisePx: 20,
  oneEuroMinCutoff: 0.5,
  oneEuroBeta: 0.001,
  saccadeVelocity: 0.75,
  fixationDispersion: 0.045,
  minFixationMs: 120,
  blinkGraceMs: 300,
  adaptiveDwell: true,
  dwellFastMs: 800,
  dwellNormalMs: 950,
  dwellSlowMs: 1300,
  minConfidence: 0.45,
  snapping: true,
  largeKeys: false,
  gazeEngine: 'auto',
  wordPrediction: true,
  learnWords: true,
  hinglish: false,
  showDiagnostics: false,
  overlayGaze: true,
  overlayHeadAxes: true,
  cameraResolution: '1280x720',
  calibrationMode: 'keyboard',
  rememberCalibration: true,
  pointerMode: 'auto-hide',
  pointerColor: 'mint',
  selectionSound: true,
  devMode: false,
};

const STORAGE_KEY = 'eyechat.settings.v1';

/** Bring preferences saved by V1/V2 builds up to the V3 defaults where they were untouched defaults. */
function migrate(o: Record<string, unknown>): Record<string, unknown> {
  const v = typeof o.settingsVersion === 'number' ? o.settingsVersion : 2;
  if (v >= SETTINGS_VERSION) return o;
  const m = { ...o };
  if (m.oneEuroMinCutoff === 0.9 && m.oneEuroBeta === 0.012) {
    m.oneEuroMinCutoff = DEFAULT_SETTINGS.oneEuroMinCutoff;
    m.oneEuroBeta = DEFAULT_SETTINGS.oneEuroBeta;
  }
  if (v < 3) {
    if (m.engine === 'v2' || m.engine === undefined) m.engine = 'v3';
  }
  if (m.filter === 'one-euro' || m.filter === undefined) m.filter = 'kalman';
  if (m.dwellFastMs === 800 && m.dwellNormalMs === 1100 && m.dwellSlowMs === 1550) {
    m.dwellFastMs = DEFAULT_SETTINGS.dwellFastMs;
    m.dwellNormalMs = DEFAULT_SETTINGS.dwellNormalMs;
    m.dwellSlowMs = DEFAULT_SETTINGS.dwellSlowMs;
  }
  if (v < 3) {
    // V3 replaces the long default calibration with the fast adaptive one.
    m.calibrationMode = 'fast';
    if (m.cursorSize === 44) m.cursorSize = DEFAULT_SETTINGS.cursorSize;
    if (m.dwellMs === 1200) m.dwellMs = DEFAULT_SETTINGS.dwellMs;
  }
  // V4: the V3 engine is replaced by V4 (evidence-based selection); hold-to-repeat
  // is off (repeated letters need an explicit look-away); V3 fast dwell (650 ms)
  // was shorter than the 800–1000 ms the V4 spec requires.
  // (v3 was the V3 default; a deliberate v2/legacy choice made in V3 is kept.)
  if (v < 4) {
    if (m.engine === 'v3' || m.engine === undefined) m.engine = 'v4';
    m.allowRepeat = false;
    if (m.calibrationMode === 'fast' || m.calibrationMode === undefined) m.calibrationMode = 'keyboard';
  }
  if ((m.dwellFastMs === 650 || m.dwellFastMs === 800) && (m.dwellNormalMs === 900 || m.dwellNormalMs === 1100)) {
    m.dwellFastMs = DEFAULT_SETTINGS.dwellFastMs;
    m.dwellNormalMs = DEFAULT_SETTINGS.dwellNormalMs;
    m.dwellSlowMs = DEFAULT_SETTINGS.dwellSlowMs;
  }
  // V5: one permanent full keyboard (no group keyboard, no zoom); V4 users move to
  // the V5 engine (unclamped gaze, 200 ms cooldown). A deliberate older choice is kept.
  if (v < 5 && (m.engine === 'v4' || m.engine === undefined)) m.engine = 'v5';
  delete m.keyboardMode;
  delete m.keyboardZoom;
  m.settingsVersion = SETTINGS_VERSION;
  return m;
}

export function sanitizeSettings(input: unknown): Settings {
  const s = { ...DEFAULT_SETTINGS };
  if (!input || typeof input !== 'object') return s;
  const o = migrate({ ...(input as Record<string, unknown>) });
  const num = (k: keyof Settings, lo: number, hi: number) =>
    typeof o[k] === 'number' && Number.isFinite(o[k]) ? clamp(o[k] as number, lo, hi) : (s[k] as number);
  const bool = (k: keyof Settings) => (typeof o[k] === 'boolean' ? (o[k] as boolean) : (s[k] as boolean));
  const pick = <T extends string>(k: keyof Settings, allowed: readonly T[]): T => (allowed.includes(o[k] as T) ? (o[k] as T) : (s[k] as T));
  return {
    settingsVersion: SETTINGS_VERSION,
    mode: pick('mode', ['eye', 'mouse'] as const),
    dwellMs: num('dwellMs', DWELL_MIN_MS, DWELL_MAX_MS),
    smoothing: num('smoothing', 0, 0.95),
    cursorSize: num('cursorSize', 16, 96),
    keyboardScale: num('keyboardScale', 0.8, 1.5),
    showCamera: bool('showCamera'),
    debugOverlay: bool('debugOverlay'),
    showHitboxes: bool('showHitboxes'),
    showQuickPhrases: bool('showQuickPhrases'),
    allowRepeat: bool('allowRepeat'),
    speakPhrases: bool('speakPhrases'),
    ttsVoiceURI: typeof o.ttsVoiceURI === 'string' ? o.ttsVoiceURI : '',
    ttsRate: num('ttsRate', 0.5, 2),
    highContrast: bool('highContrast'),
    reducedMotion: bool('reducedMotion'),
    engine: pick('engine', ['v5', 'v4', 'v3', 'v2', 'legacy'] as const),
    filter: pick('filter', ['kalman', 'one-euro', 'ema'] as const),
    kalmanNoisePx: num('kalmanNoisePx', 5, 60),
    oneEuroMinCutoff: num('oneEuroMinCutoff', 0.1, 3),
    oneEuroBeta: num('oneEuroBeta', 0, 0.02),
    saccadeVelocity: num('saccadeVelocity', 0.3, 2),
    fixationDispersion: num('fixationDispersion', 0.015, 0.12),
    minFixationMs: num('minFixationMs', 60, 300),
    blinkGraceMs: num('blinkGraceMs', 150, 700),
    adaptiveDwell: bool('adaptiveDwell'),
    dwellFastMs: num('dwellFastMs', 400, 1200),
    dwellNormalMs: num('dwellNormalMs', 600, 1600),
    dwellSlowMs: num('dwellSlowMs', 900, 2500),
    minConfidence: num('minConfidence', 0.2, 0.8),
    snapping: bool('snapping'),
    largeKeys: bool('largeKeys'),
    gazeEngine: pick('gazeEngine', ['auto', 'landmarks'] as const),
    wordPrediction: bool('wordPrediction'),
    learnWords: bool('learnWords'),
    hinglish: bool('hinglish'),
    showDiagnostics: bool('showDiagnostics'),
    overlayGaze: bool('overlayGaze'),
    overlayHeadAxes: bool('overlayHeadAxes'),
    cameraResolution: pick('cameraResolution', ['1280x720', '640x480'] as const),
    calibrationMode: pick('calibrationMode', ['keyboard', 'fast', 'precision'] as const),
    rememberCalibration: bool('rememberCalibration'),
    pointerMode: pick('pointerMode', ['visible', 'auto-hide', 'hidden'] as const),
    pointerColor: pick('pointerColor', ['mint', 'white', 'amber', 'blue'] as const),
    selectionSound: bool('selectionSound'),
    devMode: bool('devMode'),
  };
}

export function loadSettings(): Settings {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    return sanitizeSettings(raw ? JSON.parse(raw) : null);
  } catch {
    return { ...DEFAULT_SETTINGS };
  }
}

export function saveSettings(s: Settings) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(s));
  } catch {
    /* storage unavailable (private mode) — preferences simply won't persist */
  }
}
