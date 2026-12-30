/**
 * React adapter around EyeTracker + GazePipeline.
 * High-frequency data (frames, gaze samples) lives in refs and subscriptions,
 * so React only re-renders when a low-frequency status actually changes.
 */
import { useCallback, useEffect, useRef, useState } from 'react';
import type { GazeCalibration } from '../calibration/calibrationEngine';
import { AppearanceGazeEngine, type AppearanceStatus } from '../tracking/appearanceGaze';
import { EyeTracker, type FrameListener, type TrackingFrame } from '../tracking/eyeTracker';
import { GazePipeline, PostureMonitor, type GazeSample, type GazeStatus, type PipelineConfig, type PostureChange } from '../tracking/gazePipeline';
import { DRIFT_TEXT, viewportChanged } from '../utils/calibration';
import { assessConditions, type Point2, type TrackingHint } from '../utils/gazeEstimator';
import { viewportSize } from '../utils/coordinates';

export type ModelStatus = 'idle' | 'loading' | 'ready' | 'error';
export type TrackingStatus = GazeStatus | 'off' | 'starting';
export type GazeListener = (sample: GazeSample, frame: TrackingFrame) => void;

interface Options {
  stream: MediaStream | null;
  /** Run inference (camera on, eye mode selected, not paused). */
  enabled: boolean;
  pipeline: Partial<PipelineConfig>;
  /**
   * V5 engine B: 'off' (not loaded), 'cycle' (calibration: evaluate all head-pose
   * input variants round-robin) or a fixed variant index (engine B in use).
   */
  appearance?: 'off' | 'cycle' | number;
}

const viewport = viewportSize;

export function useEyeTracking({ stream, enabled, pipeline, appearance = 'off' }: Options) {
  const trackerRef = useRef<EyeTracker | null>(null);
  const pipelineRef = useRef(new GazePipeline(pipeline));
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const gazeRef = useRef<GazeSample | null>(null);
  const frameRef = useRef<TrackingFrame | null>(null);
  const listenersRef = useRef(new Set<FrameListener>());
  const gazeListenersRef = useRef(new Set<GazeListener>());
  const postureRef = useRef(new PostureMonitor());
  const postureStateRef = useRef<PostureChange | null>(null);

  const [modelStatus, setModelStatus] = useState<ModelStatus>('idle');
  const [modelError, setModelError] = useState<string | null>(null);
  const [status, setStatus] = useState<TrackingStatus>('off');
  const [hints, setHints] = useState<TrackingHint[]>([]);
  const [calibration, setCalibrationState] = useState<GazeCalibration | null>(null);
  const [invalidation, setInvalidation] = useState<string | null>(null);
  const [outOfRange, setOutOfRange] = useState<string | null>(null);
  /** The user has moved noticeably since calibration (a quick correction may help). */
  const [postureMoved, setPostureMoved] = useState<PostureChange['kind'] | null>(null);
  const appearanceRef = useRef(new AppearanceGazeEngine());
  const [appearanceStatus, setAppearanceStatus] = useState<AppearanceStatus>('off');

  // Engine B is loaded only when asked for, and released when no longer used.
  useEffect(() => {
    const engine = appearanceRef.current;
    const tracker = trackerRef.current;
    if (appearance === 'off' || !enabled) {
      if (tracker) tracker.appearance = null;
      if (engine.status !== 'off') engine.unload();
      setAppearanceStatus('off');
      return;
    }
    engine.variantMode = appearance;
    let cancelled = false;
    setAppearanceStatus(engine.status === 'ready' ? 'ready' : 'loading');
    engine
      .load()
      .then(() => {
        if (cancelled) return;
        if (trackerRef.current) trackerRef.current.appearance = engine;
        setAppearanceStatus('ready');
      })
      .catch(() => !cancelled && setAppearanceStatus('error'));
    return () => {
      cancelled = true;
    };
  }, [appearance, enabled]);

  useEffect(() => {
    const video = document.createElement('video');
    video.muted = true;
    video.playsInline = true;
    video.setAttribute('aria-hidden', 'true');
    Object.assign(video.style, { position: 'fixed', width: '2px', height: '2px', opacity: '0', pointerEvents: 'none', left: '0', top: '0' });
    document.body.appendChild(video);
    videoRef.current = video;
    const tracker = new EyeTracker();
    trackerRef.current = tracker;
    return () => {
      tracker.dispose();
      trackerRef.current = null;
      videoRef.current = null;
      video.srcObject = null;
      video.remove();
    };
  }, []);

  const pipelineKey = JSON.stringify(pipeline);
  useEffect(() => {
    pipelineRef.current.setConfig(JSON.parse(pipelineKey) as Partial<PipelineConfig>);
  }, [pipelineKey]);

  const setCalibration = useCallback((cal: GazeCalibration | null) => {
    pipelineRef.current.setCalibration(cal);
    setCalibrationState(cal);
    setOutOfRange(null);
    postureRef.current.reset();
    setPostureMoved(null);
    if (cal) setInvalidation(null);
  }, []);

  /** Apply a quick correction (normalised offset and scale about the centre). */
  const setCorrection = useCallback((offset: Point2, scale: Point2 = { x: 1, y: 1 }) => {
    pipelineRef.current.setCorrection(offset, scale);
    setCalibrationState((c) => (c ? { ...c, offset, scale } : c));
    postureRef.current.reset();
    setPostureMoved(null);
  }, []);

  /** Treat the current posture as the new reference (after a successful correction). */
  const rebasePosture = useCallback((poseRef: number[]) => {
    const cal = pipelineRef.current.calibration;
    if (!cal) return;
    const next = { ...cal, poseRef };
    pipelineRef.current.calibration = next;
    setCalibrationState(next);
  }, []);

  const invalidate = useCallback((reason: string) => {
    pipelineRef.current.setCalibration(null);
    setCalibrationState(null);
    setInvalidation(reason);
  }, []);

  useEffect(() => {
    if (!calibration) return;
    const onResize = () => {
      if (viewportChanged(calibration.viewport, viewport())) invalidate(DRIFT_TEXT.screen);
    };
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, [calibration, invalidate]);

  useEffect(() => {
    const video = videoRef.current;
    const tracker = trackerRef.current;
    if (!video || !tracker || !stream || !enabled) {
      gazeRef.current = null;
      frameRef.current = null;
      setStatus('off');
      setHints([]);
      setOutOfRange(null);
      return;
    }

    let cancelled = false;
    let lastStatus: TrackingStatus = 'starting';
    let lastOut: string | null = null;
    let lastMoved: PostureChange['kind'] | null = null;
    let lastHintKey = '';
    let lastHintTime = 0;
    setStatus('starting');

    const unsubscribe = tracker.subscribe((frame) => {
      frameRef.current = frame;
      const gaze = pipelineRef.current.process({ t: frame.t, captureT: frame.captureT, faceDetected: frame.faceDetected, features: frame.frame }, viewport());
      gazeRef.current = gaze;
      const posture = postureRef.current.update(frame.t, frame.frame, pipelineRef.current.calibration);
      postureStateRef.current = posture;
      const moved = posture?.moved ? posture.kind : null;
      if (moved !== lastMoved) {
        lastMoved = moved;
        setPostureMoved(moved);
      }
      // A natural blink keeps the previous status: the selection loop reads blinks from
      // gazeRef, and re-rendering the whole app twice per blink would be wasted work.
      if (gaze.status !== lastStatus && gaze.status !== 'blink') {
        lastStatus = gaze.status;
        setStatus(gaze.status);
      }
      if (gaze.outOfRange !== lastOut) {
        lastOut = gaze.outOfRange;
        setOutOfRange(gaze.outOfRange);
      }
      if (frame.t - lastHintTime > 700) {
        lastHintTime = frame.t;
        const next = assessConditions(frame.features, frame.brightness);
        const key = next.join(',');
        if (key !== lastHintKey) {
          lastHintKey = key;
          setHints(next);
        }
      }
      listenersRef.current.forEach((l) => l(frame));
      gazeListenersRef.current.forEach((l) => l(gaze, frame));
    });

    (async () => {
      try {
        video.srcObject = stream;
        await video.play().catch(() => undefined);
        if (!tracker.ready) {
          setModelStatus('loading');
          setModelError(null);
        }
        await tracker.init();
        if (cancelled) return;
        setModelStatus('ready');
        tracker.start(video);
      } catch (err) {
        if (cancelled) return;
        console.error('[EyeChat] model load failed', err);
        setModelStatus('error');
        setModelError(
          'The face tracking model could not be loaded. Check your internet connection (needed only if local model files are missing) and reload the page.',
        );
        setStatus('off');
      }
    })();

    return () => {
      cancelled = true;
      unsubscribe();
      tracker.stop();
      video.pause();
      video.srcObject = null;
      gazeRef.current = null;
      frameRef.current = null;
    };
  }, [stream, enabled]);

  const subscribe = useCallback((listener: FrameListener) => {
    listenersRef.current.add(listener);
    return () => {
      listenersRef.current.delete(listener);
    };
  }, []);

  const subscribeGaze = useCallback((listener: GazeListener) => {
    gazeListenersRef.current.add(listener);
    return () => {
      gazeListenersRef.current.delete(listener);
    };
  }, []);

  const clearInvalidation = useCallback(() => setInvalidation(null), []);

  return {
    appearanceStatus,
    appearanceRef,
    modelStatus,
    modelError,
    status,
    hints,
    calibration,
    setCalibration,
    setCorrection,
    rebasePosture,
    postureMoved,
    postureRef: postureStateRef,
    pipelineRef,
    invalidation,
    clearInvalidation,
    outOfRange,
    gazeRef,
    frameRef,
    subscribe,
    subscribeGaze,
  };
}

export type EyeTrackingApi = ReturnType<typeof useEyeTracking>;
