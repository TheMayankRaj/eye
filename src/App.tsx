import {
  Camera,
  Crosshair,
  Info,
  LocateFixed,
  MousePointer2,
  TriangleExclamationPoint,
} from "lucide-react";
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type ReactNode,
} from "react";
import type { GazeCalibration, Rect } from "./calibration/calibrationEngine";
import {
  clearCalibration,
  currentFingerprint,
  loadCalibration,
  saveCalibration,
} from "./calibration/calibrationStore";
import type { RunnerResult } from "./calibration/calibrationRunner";
import type {
  KeySize,
  QualityReport,
} from "./calibration/calibrationValidator";
import type { Correction } from "./calibration/quickCorrection";
import { AccuracyLab } from "./components/AccuracyLab";
import { Calibration, type CalibrationPhase } from "./components/Calibration";
import { CameraPreview } from "./components/CameraPreview";
import { FaceGuide } from "./components/FaceGuide";
import { GazeCursor } from "./components/GazeCursor";
import { GlassesView } from "./components/GlassesView";
import { Header, type StatusTone } from "./components/Header";
import { MessageComposer } from "./components/MessageComposer";
import {
  QuickCorrection,
  type CorrectionMode,
} from "./components/QuickCorrection";
import { QuickPhrases } from "./components/QuickPhrases";
import { SettingsPanel } from "./components/SettingsPanel";
import { TrackingDiagnostics } from "./components/TrackingDiagnostics";
import { VirtualKeyboard } from "./components/VirtualKeyboard";
import { WordSuggestions } from "./components/WordSuggestions";
import {
  useDwellSelection,
  type SelectionDebug,
  type SelectionSample,
} from "./hooks/useDwellSelection";
import { useEyeTracking } from "./hooks/useEyeTracking";
import {
  GazeRegistryContext,
  GazeTargetRegistry,
} from "./hooks/useGazeTargets";
import { useSettings } from "./hooks/useSettings";
import { useSpeech } from "./hooks/useSpeech";
import { useWebcam } from "./hooks/useWebcam";
import type {
  SelectionEngine,
  EngineConfig,
  SelectionOutput,
} from "./interaction/selectionEngine";
import { DEFAULT_ZOOM } from "./keyboard/keyboardZoom";
import {
  applySuggestion,
  clearUserLexicon,
  currentWordInfo,
  loadUserLexicon,
  saveUserLexicon,
  WordPredictor,
  type Suggestion,
} from "./keyboard/wordPrediction";
import { DEFAULT_BLINK_GUARD } from "./tracking/blinkGuard";
import type { FixationConfig } from "./tracking/fixationDetector";
import type { PipelineConfig } from "./tracking/gazePipeline";
import { DEFAULT_KALMAN } from "./tracking/kalmanFilter";
import type { Point2 } from "./utils/gazeEstimator";
import {
  applyKey,
  createTextState,
  withText,
  type KeyAction,
} from "./utils/keyboard";
import type { InteractionMode } from "./utils/settings";
import type { KeyRectN } from "./calibration/keyboardCalibration";
import { viewportSize } from "./utils/coordinates";
import { GazeLab } from "./components/GazeLab";

interface Notice {
  id: string;
  tone: "info" | "warn" | "error" | "sim";
  text: ReactNode;
  action?: { label: string; onClick: () => void; icon?: ReactNode };
  action2?: { label: string; onClick: () => void; icon?: ReactNode };
}

const DEFAULT_KEY: KeySize = { w: 110, h: 90 };
const BLOCKING_STATUSES = new Set([
  "out-of-range",
  "off-screen",
  "low-confidence",
  "uncalibrated",
  "no-eyes",
]);

function cameraInfo(stream: MediaStream | null) {
  const s = stream?.getVideoTracks()[0]?.getSettings();
  return s ? { deviceId: s.deviceId, width: s.width, height: s.height } : null;
}

export default function App() {
  const { settings, update, reset } = useSettings();
  const registry = useMemo(() => new GazeTargetRegistry(), []);
  const webcam = useWebcam(settings.cameraResolution);
  /** Selection pause: tracking keeps running so the user can resume with their eyes. */
  const [paused, setPaused] = useState(false);
  const eyeMode = settings.mode === "eye";
  const v3 =
    settings.engine === "v3" ||
    settings.engine === "v4" ||
    settings.engine === "v5";

  const fixationConfig: FixationConfig = useMemo(
    () => ({
      windowMs: 160,
      saccadeVelocity: settings.saccadeVelocity,
      fixationDispersion: settings.fixationDispersion,
      minFixationMs: settings.minFixationMs,
    }),
    [
      settings.saccadeVelocity,
      settings.fixationDispersion,
      settings.minFixationMs,
    ],
  );
  const pipelineConfig: Partial<PipelineConfig> = useMemo(
    () => ({
      engine: settings.engine,
      filter: settings.filter,
      oneEuro: {
        minCutoff: settings.oneEuroMinCutoff,
        beta: settings.oneEuroBeta,
        dCutoff: 1,
      },
      kalman: { ...DEFAULT_KALMAN, measurementPx: settings.kalmanNoisePx },
      blink: { ...DEFAULT_BLINK_GUARD, graceMs: settings.blinkGraceMs },
      emaSmoothing: settings.smoothing,
      fixation: fixationConfig,
      minConfidence: settings.minConfidence,
    }),
    [
      settings.engine,
      settings.filter,
      settings.oneEuroMinCutoff,
      settings.oneEuroBeta,
      settings.kalmanNoisePx,
      settings.blinkGraceMs,
      settings.smoothing,
      fixationConfig,
      settings.minConfidence,
    ],
  );

  // Engine B (appearance CNN) runs only while calibrating (to be evaluated) or when
  // the current calibration chose it on held-out validation.
  const [calibratingForEngine, setCalibratingForEngine] = useState(false);
  const [activeCalibration, setActiveCalibration] =
    useState<GazeCalibration | null>(null);
  const appearanceMode: "off" | "cycle" | number =
    settings.gazeEngine === "landmarks" || settings.engine === "legacy"
      ? "off"
      : calibratingForEngine
        ? "cycle"
        : activeCalibration?.engines?.chosen === "appearance"
          ? (activeCalibration.engines.appearanceVariant ?? 0)
          : "off";
  const tracking = useEyeTracking({
    stream: webcam.stream,
    enabled: eyeMode,
    pipeline: pipelineConfig,
    appearance: appearanceMode,
  });
  useEffect(
    () => setActiveCalibration(tracking.calibration),
    [tracking.calibration],
  );
  const speech = useSpeech(settings.ttsVoiceURI, settings.ttsRate);

  const [view, setView] = useState<"main" | "glasses">("main");
  const [calibrating, setCalibrating] = useState(false);
  const [calPhase, setCalPhase] = useState<CalibrationPhase>("guide");
  useEffect(
    () => setCalibratingForEngine(calibrating && calPhase !== "result"),
    [calibrating, calPhase],
  );
  const [report, setReport] = useState<QualityReport | null>(null);
  const [lastRun, setLastRun] = useState<RunnerResult | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [correction, setCorrectionMode] = useState<CorrectionMode | null>(null);
  const [labOpen, setLabOpen] = useState(false);
  const [gazeLabOpen, setGazeLabOpen] = useState(false);
  const selectionOutputRef = useRef<SelectionOutput | null>(null);
  const interceptRef = useRef<((id: string) => boolean) | null>(null);
  const [phrasesOpen, setPhrasesOpen] = useState(true);
  const [text, setText] = useState(() => createTextState());
  const [now, setNow] = useState(() => performance.now());
  const [fullscreen, setFullscreen] = useState(false);
  const [keyboardRect, setKeyboardRect] = useState<Rect | null>(null);
  const [keySize, setKeySize] = useState<KeySize>(DEFAULT_KEY);
  const [keyRects, setKeyRects] = useState<KeyRectN[]>([]);
  /** True while the gaze rests on a suggestion card (freezes the list). A boolean, so other focus changes don't re-render. */
  const [suggestionFocused, setSuggestionFocused] = useState(false);
  const [restoreNote, setRestoreNote] = useState<string | null>(null);

  const cursorRef = useRef<HTMLDivElement>(null);
  const previewRef = useRef<HTMLDivElement>(null);
  const mouseRef = useRef<Point2 | null>(null);
  const debugRef = useRef<SelectionDebug | null>(null);
  const engineRef = useRef<SelectionEngine | null>(null);
  const keyboardRef = useRef<HTMLDivElement>(null);
  const restoreTried = useRef(false);
  const autoCalibrated = useRef(false);
  const correctionApplied = useRef(false);

  const calibrated = tracking.calibration !== null;
  const trackerReady =
    eyeMode && webcam.status === "on" && tracking.modelStatus === "ready";
  const canCalibrate = trackerReady;
  const canAdjust = trackerReady && calibrated && settings.engine !== "legacy";

  // ---- Word prediction (offline, local) ----
  const predictor = useMemo(
    () =>
      new WordPredictor(
        { hinglish: settings.hinglish, personalization: settings.learnWords },
        loadUserLexicon(),
      ),
    [settings.hinglish, settings.learnWords],
  );
  const liveSuggestions = useMemo(
    () => (settings.wordPrediction ? predictor.suggest(text.text, 3) : []),
    [predictor, text.text, settings.wordPrediction],
  );
  const frozen = useRef<Suggestion[]>([]);
  // Keep suggestion targets stable while the gaze rests on one of them.
  const suggestions = suggestionFocused ? frozen.current : liveSuggestions;
  frozen.current = suggestions;

  const prevText = useRef(text.text);
  useEffect(() => {
    if (settings.learnWords) {
      predictor.observe(prevText.current, text.text);
      saveUserLexicon(predictor.user);
    }
    prevText.current = text.text;
  }, [text.text, predictor, settings.learnWords]);

  // ---- Measure keyboard region + key size (for calibration targets and accuracy reports) ----
  useEffect(() => {
    const measure = () => {
      const kb = keyboardRef.current?.getBoundingClientRect();
      const { width: W, height: H } = viewportSize();
      if (kb && kb.width > 0)
        setKeyboardRect({
          x: kb.left / W,
          y: kb.top / H,
          w: kb.width / W,
          h: kb.height / H,
        });
      const key = document
        .querySelector<HTMLElement>('[data-gaze-id="kb-char-113"]')
        ?.getBoundingClientRect();
      if (key && key.width > 0) setKeySize({ w: key.width, h: key.height });
      // Real target rectangles (every key + the suggestion cards) for keyboard calibration,
      // measured with getBoundingClientRect in the same CSS-px space as gaze.
      const rects: KeyRectN[] = [];
      document
        .querySelectorAll<HTMLElement>(
          '[data-gaze-id^="kb-"], [data-gaze-id^="sugg-"]',
        )
        .forEach((el) => {
          const r = el.getBoundingClientRect();
          if (r.width > 0 && r.height > 0)
            rects.push({
              id: el.dataset.gazeId!,
              x: r.left / W,
              y: r.top / H,
              w: r.width / W,
              h: r.height / H,
            });
        });
      setKeyRects(rects);
    };
    measure();
    const ro = new ResizeObserver(measure);
    if (keyboardRef.current) ro.observe(keyboardRef.current);
    window.addEventListener("resize", measure);
    return () => {
      ro.disconnect();
      window.removeEventListener("resize", measure);
    };
  }, [
    view,
    settings.keyboardScale,
    settings.largeKeys,
    settings.showQuickPhrases,
    settings.wordPrediction,
    settings.showCamera,
  ]);

  // ---- Gaze source for selection: real eye tracking or explicit mouse fallback ----
  useEffect(() => {
    const move = (e: PointerEvent) =>
      (mouseRef.current = { x: e.clientX, y: e.clientY });
    const leave = () => (mouseRef.current = null);
    window.addEventListener("pointermove", move);
    document.documentElement.addEventListener("pointerleave", leave);
    return () => {
      window.removeEventListener("pointermove", move);
      document.documentElement.removeEventListener("pointerleave", leave);
    };
  }, []);

  const getSample = useCallback((): SelectionSample | null => {
    if (!eyeMode)
      return mouseRef.current
        ? { source: "mouse", point: mouseRef.current, t: performance.now() }
        : null;
    const g = tracking.gazeRef.current;
    if (!g || g.status === "no-face") return null;
    return {
      source: "eye",
      t: g.t,
      captureT: g.captureT,
      point: g.point,
      raw: g.raw,
      confidence: g.confidence,
      fixation: g.fixation,
      blocked: BLOCKING_STATUSES.has(g.status),
      paused: g.status !== "ok",
      blink: g.status === "blink",
      closed: g.status === "eyes-closed",
    };
  }, [eyeMode, tracking.gazeRef]);

  const overlayBlocksDwell = calibrating ? calPhase !== "result" : false;
  const dwellEnabled = eyeMode
    ? calibrated && !overlayBlocksDwell
    : !calibrating;

  const engineConfig: EngineConfig = useMemo(
    () => ({
      engine: eyeMode ? settings.engine : "v5",
      dwell: {
        adaptive: settings.adaptiveDwell,
        dwellMs: settings.dwellMs,
        fastMs: settings.dwellFastMs,
        normalMs: settings.dwellNormalMs,
        slowMs: settings.dwellSlowMs,
        minConfidence: settings.minConfidence,
        allowRepeat: settings.allowRepeat,
      },
      scoring: { snapping: settings.snapping },
      fixation: fixationConfig,
      // V5: no keyboard zoom — every key stays at its position (spec §1).
      zoom: { ...DEFAULT_ZOOM, enabled: false },
      snapToItem: settings.snapping,
    }),
    [
      eyeMode,
      settings.engine,
      settings.adaptiveDwell,
      settings.dwellMs,
      settings.dwellFastMs,
      settings.dwellNormalMs,
      settings.dwellSlowMs,
      settings.minConfidence,
      settings.allowRepeat,
      settings.snapping,
      fixationConfig,
    ],
  );

  const onFocusChange = useCallback((id: string | null) => {
    const s = !!id && id.startsWith("sugg-");
    setSuggestionFocused((prev) => (prev === s ? prev : s));
  }, []);

  useDwellSelection({
    registry,
    getSample,
    enabled: dwellEnabled,
    paused: paused && eyeMode,
    config: engineConfig,
    cursorRef,
    previewRef,
    outputRef: selectionOutputRef,
    interceptRef,
    pointer: settings.pointerMode,
    sound: settings.selectionSound,
    onFocusChange,
    debugRef,
    engineRef,
  });

  // ---- Text actions ----
  useEffect(() => {
    if (!text.clearArmedUntil) return;
    const t = window.setTimeout(
      () => setNow(performance.now()),
      Math.max(text.clearArmedUntil - performance.now(), 0) + 20,
    );
    return () => window.clearTimeout(t);
  }, [text.clearArmedUntil]);

  const onAction = useCallback(
    (action: KeyAction) => {
      if (action.type === "speak") {
        speech.toggle(text.text);
        return;
      }
      const t = performance.now();
      setNow(t);
      setText((s) => applyKey(s, action, t));
    },
    [speech, text.text],
  );

  const onSuggestion = useCallback(
    (word: string) => {
      setText((s) => {
        const { prevWord } = currentWordInfo(s.text);
        if (settings.learnWords) {
          predictor.learn(word, prevWord);
          saveUserLexicon(predictor.user);
        }
        return withText(s, applySuggestion(s.text, word));
      });
    },
    [predictor, settings.learnWords],
  );

  const onPhrase = useCallback(
    (phrase: string) => {
      onAction({ type: "insert", value: phrase });
      if (settings.speakPhrases) speech.speak(phrase);
    },
    [onAction, settings.speakPhrases, speech],
  );

  // ---- Mode / camera / calibration ----
  const changeMode = useCallback(
    (m: InteractionMode) => {
      update("mode", m);
      if (m === "eye" && webcam.status !== "on") void webcam.start();
      if (m === "mouse") {
        webcam.stop();
        setCalibrating(false);
        setCorrectionMode(null);
        setPaused(false);
      }
    },
    [update, webcam],
  );

  // Changing resolution restarts the camera so the new constraint applies.
  const resolutionRef = useRef(settings.cameraResolution);
  useEffect(() => {
    if (resolutionRef.current === settings.cameraResolution) return;
    resolutionRef.current = settings.cameraResolution;
    if (webcam.status === "on") {
      webcam.stop();
      window.setTimeout(() => void webcam.start(), 50);
    }
  }, [settings.cameraResolution, webcam]);

  const startCalibration = useCallback(() => {
    if (!canCalibrate) return;
    setSettingsOpen(false);
    setCorrectionMode(null);
    setLabOpen(false);
    setView("main");
    setCalPhase("guide");
    setCalibrating(true);
  }, [canCalibrate]);

  const startAdjust = useCallback(() => {
    if (!canAdjust) return;
    setSettingsOpen(false);
    correctionApplied.current = false;
    setCorrectionMode("correct");
  }, [canAdjust]);

  const { setCalibration, setCorrection, rebasePosture } = tracking;
  const onFitted = useCallback(
    (cal: GazeCalibration) => {
      setCalibration(cal);
      setReport(null);
    },
    [setCalibration],
  );
  const onAccept = useCallback(
    (cal: GazeCalibration, r: QualityReport, result: RunnerResult) => {
      setReport(r);
      setLastRun(result);
      setCalibrating(false);
      setRestoreNote(null);
      if (settings.rememberCalibration)
        saveCalibration(cal, currentFingerprint(cameraInfo(webcam.stream)));
    },
    [settings.rememberCalibration, webcam.stream],
  );
  // V5: the only layout change ever offered is larger keys (same full keyboard, more height).
  const onRecommendation = useCallback(
    () => update("largeKeys", true),
    [update],
  );
  const cancelCalibration = useCallback(() => setCalibrating(false), []);

  // Quick correction / saved-calibration check.
  const onCorrectionApply = useCallback(
    (c: Correction, poseRef: number[] | null) => {
      correctionApplied.current = true;
      setCorrection(c.offset, c.scale);
      if (poseRef) rebasePosture(poseRef);
    },
    [setCorrection, rebasePosture],
  );
  const correctionModeRef = useRef(correction);
  correctionModeRef.current = correction;
  const closeCorrection = useCallback(() => {
    if (correctionModeRef.current === "restore" && !correctionApplied.current) {
      // A saved calibration is only reused after it passes the check.
      setCalibration(null);
      clearCalibration();
      setRestoreNote("The saved calibration did not match your current setup.");
    }
    setCorrectionMode(null);
  }, [setCalibration]);
  const correctionRecalibrate = useCallback(() => {
    if (correctionModeRef.current === "restore") {
      setCalibration(null);
      clearCalibration();
    }
    setCorrectionMode(null);
    window.setTimeout(startCalibration, 0);
  }, [setCalibration, startCalibration]);

  // Remember the latest correction together with the calibration.
  useEffect(() => {
    if (
      correction === null &&
      tracking.calibration &&
      settings.rememberCalibration &&
      correctionApplied.current
    ) {
      saveCalibration(
        tracking.calibration,
        currentFingerprint(cameraInfo(webcam.stream)),
      );
      correctionApplied.current = false;
    }
  }, [
    correction,
    tracking.calibration,
    settings.rememberCalibration,
    webcam.stream,
  ]);

  // ---- Start-up: reuse a stored calibration (after validation), otherwise calibrate ----
  useEffect(() => {
    if (
      !trackerReady ||
      calibrated ||
      calibrating ||
      correction ||
      restoreTried.current
    )
      return;
    if (tracking.status === "starting" || tracking.status === "off") return;
    restoreTried.current = true;
    if (settings.rememberCalibration) {
      const loaded = loadCalibration(
        currentFingerprint(cameraInfo(webcam.stream)),
      );
      if (loaded?.ok) {
        setCalibration(loaded.calibration);
        correctionApplied.current = false;
        setCorrectionMode("restore");
        return;
      }
      if (loaded && !loaded.ok) {
        clearCalibration();
        setRestoreNote(`Saved calibration not used: ${loaded.reason}.`);
      }
    }
    if (!autoCalibrated.current) {
      autoCalibrated.current = true;
      startCalibration();
    }
  }, [
    trackerReady,
    calibrated,
    calibrating,
    correction,
    tracking.status,
    settings.rememberCalibration,
    webcam.stream,
    setCalibration,
    startCalibration,
  ]);

  useEffect(() => {
    if (!tracking.calibration) {
      setReport(null);
      setLastRun(null);
    }
  }, [tracking.calibration]);

  useEffect(() => {
    if ((calibrating || correction) && (webcam.status !== "on" || !eyeMode)) {
      setCalibrating(false);
      setCorrectionMode(null);
    }
  }, [calibrating, correction, webcam.status, eyeMode]);

  // ---- Fullscreen ----
  useEffect(() => {
    const onChange = () => setFullscreen(!!document.fullscreenElement);
    document.addEventListener("fullscreenchange", onChange);
    return () => document.removeEventListener("fullscreenchange", onChange);
  }, []);
  const toggleFullscreen = () => {
    if (document.fullscreenElement) void document.exitFullscreen();
    else
      void document.documentElement
        .requestFullscreen?.()
        .catch(() => undefined);
  };

  useEffect(() => {
    if (!settingsOpen) return;
    const onKey = (e: KeyboardEvent) =>
      e.key === "Escape" && setSettingsOpen(false);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [settingsOpen]);

  // Ctrl/Cmd + Shift + P toggles the selection pause (keyboard access for carers).
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "p" && (e.metaKey || e.ctrlKey) && e.shiftKey) {
        e.preventDefault();
        setPaused((p) => !p);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  // ---- Status presentation ----
  const status = ((): { label: string; tone: StatusTone } => {
    if (!eyeMode) return { label: "Mouse mode", tone: "warn" };
    if (webcam.status === "error")
      return { label: "Camera unavailable", tone: "error" };
    if (webcam.status !== "on")
      return {
        label: webcam.status === "starting" ? "Starting camera" : "Camera off",
        tone: "off",
      };
    if (tracking.modelStatus === "loading" || tracking.modelStatus === "idle")
      return { label: "Starting", tone: "warn" };
    if (tracking.modelStatus === "error")
      return { label: "Model error", tone: "error" };
    if (paused) return { label: "Paused", tone: "warn" };
    switch (tracking.status) {
      case "ok":
      case "blink":
        return calibrated
          ? { label: "Tracking ready", tone: "ok" }
          : { label: "Calibration needed", tone: "warn" };
      case "uncalibrated":
        return { label: "Calibration needed", tone: "warn" };
      case "eyes-closed":
        return { label: "Eyes closed", tone: "warn" };
      case "low-confidence":
        return { label: "Low confidence", tone: "warn" };
      case "out-of-range":
        return { label: "Out of range", tone: "warn" };
      case "no-face":
        return { label: "Face not found", tone: "error" };
      case "no-eyes":
        return { label: "Eyes not visible", tone: "error" };
      default:
        return { label: "Starting", tone: "warn" };
    }
  })();

  const calibrationSummary = !eyeMode
    ? "Calibration is only used with real eye tracking."
    : calibrated
      ? report
        ? `Calibrated (${tracking.calibration!.mode}${lastRun ? `, ${(lastRun.durationMs / 1000).toFixed(1)} s` : ""}) — typical error ${Math.round(report.meanErrorPx)} px, key hit rate ${Math.round(report.hitRate * 100)}%.`
        : `Calibrated (${tracking.calibration!.mode}).`
      : "Not calibrated.";

  const showGuide =
    eyeMode &&
    trackerReady &&
    !calibrating &&
    !correction &&
    (tracking.status === "no-face" ||
      tracking.status === "no-eyes" ||
      tracking.status === "out-of-range" ||
      tracking.status === "low-confidence" ||
      tracking.hints.length > 0);

  const notices: Notice[] = [];
  if (eyeMode) {
    if (webcam.error) {
      notices.push({
        id: "cam-err",
        tone: "error",
        text: webcam.error,
        action: {
          label: "Retry camera",
          onClick: () => void webcam.start(),
          icon: <Camera size={16} />,
        },
        action2: {
          label: "Use mouse",
          onClick: () => changeMode("mouse"),
          icon: <MousePointer2 size={16} />,
        },
      });
    } else if (webcam.status === "off") {
      notices.push({
        id: "cam-off",
        tone: "info",
        text: "Start the camera to type with your eyes. Video is processed on this device and never uploaded.",
        action: {
          label: "Start camera",
          onClick: () => void webcam.start(),
          icon: <Camera size={16} />,
        },
        action2: {
          label: "Use mouse",
          onClick: () => changeMode("mouse"),
          icon: <MousePointer2 size={16} />,
        },
      });
    }
    if (tracking.modelError)
      notices.push({
        id: "model-err",
        tone: "error",
        text: tracking.modelError,
      });
    if (tracking.invalidation)
      notices.push({
        id: "invalid",
        tone: "warn",
        text: `Calibration was reset: ${tracking.invalidation}`,
        action: {
          label: "Calibrate",
          onClick: startCalibration,
          icon: <Crosshair size={16} />,
        },
      });
    else if (trackerReady && !calibrated && !calibrating && !correction)
      notices.push({
        id: "calib",
        tone: "info",
        text:
          restoreNote ??
          "A short calibration on the keyboard (about 11 s, up to ~16 s if a region needs refining) maps your eyes to the screen.",
        action: {
          label: "Calibrate",
          onClick: startCalibration,
          icon: <Crosshair size={16} />,
        },
      });
    if (calibrated && !paused && !correction && tracking.outOfRange)
      notices.push({
        id: "range",
        tone: "warn",
        text: `Your ${tracking.outOfRange} is outside the calibrated range — selection is paused.`,
        action: canAdjust
          ? {
              label: "Adjust",
              onClick: startAdjust,
              icon: <LocateFixed size={16} />,
            }
          : undefined,
        action2: {
          label: "Recalibrate",
          onClick: startCalibration,
          icon: <Crosshair size={16} />,
        },
      });
    else if (
      calibrated &&
      !paused &&
      !correction &&
      tracking.postureMoved &&
      v3
    )
      notices.push({
        id: "posture",
        tone: "info",
        text:
          tracking.postureMoved === "distance"
            ? "You moved closer or farther since calibrating. A 2-second adjustment keeps accuracy high."
            : "You moved since calibrating. A 2-second adjustment keeps accuracy high.",
        action: canAdjust
          ? {
              label: "Adjust",
              onClick: startAdjust,
              icon: <LocateFixed size={16} />,
            }
          : undefined,
      });
  } else {
    notices.push({
      id: "sim",
      tone: "sim",
      text: "Mouse mode — the pointer stands in for gaze. This is an accessibility fallback, not eye tracking, and says nothing about tracking accuracy.",
      action: {
        label: "Use eye tracking",
        onClick: () => changeMode("eye"),
        icon: <Crosshair size={16} />,
      },
    });
  }
  if (speech.error)
    notices.push({ id: "tts", tone: "warn", text: speech.error });

  const clearArmed = text.clearArmedUntil > 0 && now <= text.clearArmedUntil;
  const keyScale = settings.keyboardScale * (settings.largeKeys ? 1.2 : 1);
  const cameraOpen = eyeMode && settings.showCamera;
  const engineLabel =
    eyeMode && settings.engine !== "v5"
      ? (
          {
            v4: "V4 engine",
            v3: "V3 engine",
            v2: "V2 engine",
            legacy: "V1 engine",
          } as const
        )[settings.engine]
      : null;

  return (
    <GazeRegistryContext.Provider value={registry}>
      <div
        className="app"
        data-view={view}
        data-paused={(paused && eyeMode) || undefined}
        data-contrast={settings.highContrast ? "high" : undefined}
        data-reduce-motion={settings.reducedMotion || undefined}
        data-large-keys={settings.largeKeys || undefined}
        data-hitboxes={(settings.devMode && settings.showHitboxes) || undefined}
        data-diagnostics={
          (eyeMode &&
            settings.devMode &&
            settings.showDiagnostics &&
            view === "main") ||
          undefined
        }
        style={{ "--key-scale": keyScale } as CSSProperties}
      >
        {view === "main" ? (
          <>
            <Header
              status={status}
              mode={settings.mode}
              onModeChange={changeMode}
              paused={paused}
              onTogglePause={() => setPaused((p) => !p)}
              canAdjust={canAdjust}
              onAdjust={startAdjust}
              canCalibrate={canCalibrate}
              onCalibrate={startCalibration}
              onSettings={() => setSettingsOpen(true)}
              onGlasses={() => setView("glasses")}
              cameraOpen={cameraOpen}
              onToggleCamera={() => update("showCamera", !settings.showCamera)}
              fullscreen={fullscreen}
              onFullscreen={toggleFullscreen}
              devMode={settings.devMode}
              diagnostics={settings.showDiagnostics}
              onToggleDiagnostics={() =>
                update("showDiagnostics", !settings.showDiagnostics)
              }
              onLab={() => setLabOpen(true)}
              onGazeLab={() => {
                setView("main");
                setGazeLabOpen(true);
              }}
              engineLabel={engineLabel}
            />

            <main className="workspace" data-camera={cameraOpen || undefined}>
              <div className="workspace__top">
                <MessageComposer
                  text={text.text}
                  clearArmed={clearArmed}
                  speaking={speech.speaking}
                  ttsSupported={speech.supported}
                  onClear={() => onAction({ type: "clear" })}
                  onSpeak={() => speech.toggle(text.text)}
                  overlay={
                    (notices.length > 0 || showGuide) && (
                      <div className="notices" role="status" aria-live="polite">
                        {showGuide && (
                          <FaceGuide subscribe={tracking.subscribe} compact />
                        )}
                        {notices.slice(0, 1).map((n) => (
                          <div key={n.id} className="notice" data-tone={n.tone}>
                            {n.tone === "error" || n.tone === "warn" ? (
                              <TriangleExclamationPoint size={16} aria-hidden />
                            ) : n.tone === "sim" ? (
                              <MousePointer2 size={16} aria-hidden />
                            ) : (
                              <Info size={16} aria-hidden />
                            )}
                            <span className="notice__text">{n.text}</span>
                            {n.action && (
                              <button
                                type="button"
                                className="button button--small button--primary"
                                onClick={n.action.onClick}
                              >
                                {n.action.icon}
                                {n.action.label}
                              </button>
                            )}
                            {n.action2 && (
                              <button
                                type="button"
                                className="button button--small"
                                onClick={n.action2.onClick}
                              >
                                {n.action2.icon}
                                {n.action2.label}
                              </button>
                            )}
                          </div>
                        ))}
                      </div>
                    )
                  }
                />
                {eyeMode && (
                  <div
                    ref={previewRef}
                    className="candidate-preview"
                    data-visible="false"
                    aria-hidden="true"
                  >
                    <svg
                      viewBox="0 0 64 64"
                      className="candidate-preview__ring"
                    >
                      <circle cx="32" cy="32" r="29" pathLength={1} />
                      <circle
                        cx="32"
                        cy="32"
                        r="29"
                        pathLength={1}
                        className="candidate-preview__progress"
                      />
                    </svg>
                    <span className="candidate-preview__label" />
                    <span className="candidate-preview__hint">
                      Look away to cancel
                    </span>
                  </div>
                )}
                {cameraOpen && (
                  <CameraPreview
                    stream={webcam.stream}
                    cameraStatus={webcam.status}
                    collapsed={false}
                    onToggle={() => update("showCamera", false)}
                    onStart={() => void webcam.start()}
                    onStop={webcam.stop}
                    debug={settings.debugOverlay}
                    overlayGaze={settings.overlayGaze}
                    overlayHeadAxes={settings.overlayHeadAxes}
                    subscribe={tracking.subscribe}
                    statusText={status.label}
                  />
                )}
              </div>
              {settings.showQuickPhrases && (
                <QuickPhrases
                  open={phrasesOpen}
                  onToggle={() => setPhrasesOpen((o) => !o)}
                  onSelect={onPhrase}
                />
              )}
              {settings.wordPrediction && (
                <WordSuggestions
                  suggestions={suggestions}
                  onSelect={onSuggestion}
                />
              )}
              <div className="keyboard-host" ref={keyboardRef}>
                <VirtualKeyboard
                  state={text}
                  onAction={onAction}
                  speaking={speech.speaking}
                  now={now}
                />
              </div>
            </main>

            {paused && eyeMode && (
              <div className="paused-banner" role="status">
                Selection paused — look at <strong>Resume</strong> or press it
                to continue. Your message is kept.
              </div>
            )}
          </>
        ) : (
          <GlassesView
            onExit={() => setView("main")}
            speech={speech}
            simulation={!eyeMode}
            trackingLabel={
              calibrated
                ? `Eye tracking · ${status.label}`
                : "Eye tracking · calibration required"
            }
            trackingOk={!eyeMode || (calibrated && tracking.status === "ok")}
          />
        )}

        {calibrating && (
          <Calibration
            subscribe={tracking.subscribe}
            mode={settings.calibrationMode}
            onModeChange={(m) => update("calibrationMode", m)}
            keyboardRect={keyboardRect}
            keys={keyRects}
            keySize={keySize}
            onFitted={onFitted}
            onAccept={onAccept}
            onRecommendation={onRecommendation}
            onCancel={cancelCalibration}
            onPhaseChange={setCalPhase}
          />
        )}

        {correction && tracking.calibration && (
          <QuickCorrection
            mode={correction}
            subscribeGaze={tracking.subscribeGaze}
            calibration={tracking.calibration}
            postureKind={tracking.postureMoved}
            onApply={onCorrectionApply}
            onClose={closeCorrection}
            onRecalibrate={correctionRecalibrate}
          />
        )}

        {gazeLabOpen && (
          <GazeLab
            subscribeGaze={tracking.subscribeGaze}
            outputRef={selectionOutputRef}
            interceptRef={interceptRef}
            engine={settings.engine}
            calibration={tracking.calibration}
            calibrationMs={
              lastRun?.durationMs ?? tracking.calibration?.durationMs ?? null
            }
            appearanceStatus={tracking.appearanceStatus}
            onApplyRecommendation={(m) => {
              if (m === "larger-keys") update("largeKeys", true);
              if (m === "recalibrate") {
                setGazeLabOpen(false);
                window.setTimeout(startCalibration, 0);
              }
            }}
            onClose={() => setGazeLabOpen(false)}
          />
        )}

        {labOpen && (
          <AccuracyLab
            subscribeGaze={tracking.subscribeGaze}
            pipelineRef={tracking.pipelineRef}
            debugRef={debugRef}
            engine={settings.engine}
            onEngineChange={(e) => update("engine", e)}
            calibrationMode={tracking.calibration?.mode ?? "none"}
            calibrationMs={
              lastRun?.durationMs ?? tracking.calibration?.durationMs ?? null
            }
            validationErrorPx={report?.meanErrorPx ?? null}
            calibrated={eyeMode && calibrated && webcam.status === "on"}
            keySize={keySize}
            onClose={() => setLabOpen(false)}
          />
        )}

        {settingsOpen && (
          <SettingsPanel
            settings={settings}
            update={update}
            reset={reset}
            speech={speech}
            onClose={() => setSettingsOpen(false)}
            onRecalibrate={startCalibration}
            canCalibrate={canCalibrate}
            calibrationSummary={calibrationSummary}
            onAdjust={startAdjust}
            canAdjust={canAdjust}
            onForgetWords={() => {
              clearUserLexicon();
              predictor.user = { unigrams: {}, bigrams: {} };
            }}
            onForgetCalibration={clearCalibration}
          />
        )}

        {eyeMode &&
          settings.devMode &&
          settings.showDiagnostics &&
          view === "main" && (
            <TrackingDiagnostics
              gazeRef={tracking.gazeRef}
              frameRef={tracking.frameRef}
              debugRef={debugRef}
              calibration={tracking.calibration}
              report={report}
              engine={settings.engine.toUpperCase()}
              pipelineRef={tracking.pipelineRef}
              postureRef={tracking.postureRef}
              appearanceStatus={tracking.appearanceStatus}
            />
          )}

        <GazeCursor
          ref={cursorRef}
          size={settings.cursorSize}
          color={settings.pointerColor}
          simulation={!eyeMode}
          showRaw={eyeMode && settings.devMode && settings.showDiagnostics}
        />
      </div>
    </GazeRegistryContext.Provider>
  );
}
