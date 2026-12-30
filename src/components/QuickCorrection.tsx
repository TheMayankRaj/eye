import { useEffect, useRef, useState, type CSSProperties } from 'react';
import type { GazeCalibration } from '../calibration/calibrationEngine';
import { CORRECTION_POINTS, estimateCorrection, wantsThreePoints, type Correction, type CorrectionRecord, type CorrectionResult } from '../calibration/quickCorrection';
import type { GazeListener } from '../hooks/useEyeTracking';
import type { Point2 } from '../utils/gazeEstimator';
import { median } from '../utils/smoothing';
import { GazeButton } from './CalibrationQualityReport';
import { viewportSize } from '../utils/coordinates';

const SETTLE_MS = 300;
const MIN_COLLECT_MS = 450;
const MAX_COLLECT_MS = 1800;
const MIN_SAMPLES = 15;
/** Saved calibrations are reused only if the centre check is within this error (fraction of the diagonal). */
const RESTORE_MAX_ERROR = 0.05;

export type CorrectionMode = 'correct' | 'restore';

interface Props {
  mode: CorrectionMode;
  subscribeGaze: (l: GazeListener) => () => void;
  calibration: GazeCalibration;
  postureKind: 'distance' | 'position' | 'rotation' | null;
  /** Apply the correction and the posture it was measured in. */
  onApply: (c: Correction, poseRef: number[] | null) => void;
  onClose: () => void;
  onRecalibrate: () => void;
}

/**
 * Instant recovery: one dot (≈ 1–1.5 s) for a small offset, two more (≈ 2–3 s
 * total) when the mapping itself changed. Also used to validate a saved
 * calibration before reusing it.
 */
export function QuickCorrection({ mode, subscribeGaze, calibration, postureKind, onApply, onClose, onRecalibrate }: Props) {
  const [pointIdx, setPointIdx] = useState(0);
  const [progress, setProgress] = useState(0);
  const [result, setResult] = useState<CorrectionResult | null>(null);
  const [done, setDone] = useState(false);
  const st = useRef({
    t0: null as number | null,
    preds: [] as Point2[],
    records: [] as CorrectionRecord[],
    poses: [] as number[][],
    idx: 0,
    finished: false,
    startedAt: performance.now(),
  });
  const calRef = useRef(calibration);
  const applyRef = useRef(onApply);
  applyRef.current = onApply;

  useEffect(() => {
    return subscribeGaze((g) => {
      const s = st.current;
      if (s.finished) return;
      s.t0 ??= g.t;
      const el = g.t - s.t0;
      if (el > SETTLE_MS && g.modelPoint && (g.status === 'ok' || g.status === 'out-of-range') && g.blink === 'open') {
        s.preds.push(g.modelPoint);
        if (g.pose) s.poses.push([g.pose.yaw, g.pose.pitch, g.pose.roll, g.pose.tx, g.pose.ty, g.pose.tz]);
      }
      setProgress(Math.min(Math.max((el - SETTLE_MS) / MIN_COLLECT_MS, 0), 1));
      const enough = s.preds.length >= MIN_SAMPLES && el >= SETTLE_MS + MIN_COLLECT_MS;
      if (!enough && el < SETTLE_MS + MAX_COLLECT_MS) return;

      s.records.push({ target: CORRECTION_POINTS[s.idx], predictions: s.preds });
      s.preds = [];
      s.t0 = null;
      const vp = viewportSize();
      const cal = calRef.current;
      const prev: Correction = { offset: cal.offset, scale: cal.scale ?? { x: 1, y: 1 } };
      const est = estimateCorrection(s.records, vp, prev);

      const next = () => {
        s.idx++;
        setPointIdx(s.idx);
        setProgress(0);
      };
      if (s.idx === 0) {
        // Restore mode: a large error at the centre means the saved calibration no longer fits.
        const diag = Math.hypot(vp.width, vp.height);
        if (mode === 'restore' && est.errorBeforePx / diag > RESTORE_MAX_ERROR * 2.5) {
          s.finished = true;
          setResult({ ...est, accepted: false, recommendFull: true, reason: 'The saved calibration no longer matches — a new calibration is needed.' });
          return;
        }
        const needMore = mode === 'restore' ? est.errorBeforePx / diag > RESTORE_MAX_ERROR : wantsThreePoints(est, postureKind);
        if (needMore || (!est.accepted && !est.recommendFull)) return next();
      } else if (s.idx < CORRECTION_POINTS.length - 1) {
        return next();
      }
      s.finished = true;
      if (est.accepted) {
        const poseRef = s.poses.length > 8 ? [0, 1, 2, 3, 4, 5].map((i) => median(s.poses.map((p) => p[i]))) : null;
        applyRef.current({ offset: est.offset, scale: est.scale }, poseRef);
      }
      setResult(est);
    });
  }, [subscribeGaze, mode, postureKind]);

  // A successful correction closes by itself after a short confirmation.
  useEffect(() => {
    if (!result?.accepted) return;
    setDone(true);
    const t = window.setTimeout(onClose, 1100);
    return () => window.clearTimeout(t);
  }, [result, onClose]);

  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === 'Escape' && onClose();
    window.addEventListener('keydown', k);
    return () => window.removeEventListener('keydown', k);
  }, [onClose]);

  const target = CORRECTION_POINTS[pointIdx];
  const elapsed = ((performance.now() - st.current.startedAt) / 1000).toFixed(1);

  if (result && done) {
    return (
      <div className="calibration calibration--light" role="status" aria-live="polite">
        <div className="toast-card">
          {mode === 'restore' ? 'Saved calibration restored' : 'Gaze adjusted'} · {result.points}-point · {elapsed} s
        </div>
      </div>
    );
  }

  return (
    <div
      className="calibration"
      data-phase={result ? 'result' : 'run'}
      role="dialog"
      aria-modal="true"
      aria-label={mode === 'restore' ? 'Checking saved calibration' : 'Quick correction'}
    >
      {!result ? (
        <>
          <div className="calibration__hint-line" style={{ top: target.y > 0.55 ? '24%' : '66%' }}>
            {mode === 'restore' ? 'Checking your saved calibration — look at the dot.' : 'Look at the dot.'}
          </div>
          <div className="calib-target" style={{ left: `${target.x * 100}%`, top: `${target.y * 100}%`, '--p': progress } as CSSProperties} aria-hidden="true">
            <span className="calib-target__ring" />
            <span className="calib-target__dot" />
          </div>
        </>
      ) : (
        <div className="sheet">
          <h2>{result.recommendFull ? 'A new calibration is needed' : 'Correction not applied'}</h2>
          <p className="sheet__text">{result.reason}</p>
          <div className="sheet__actions">
            <GazeButton id="qc-full" primary onSelect={onRecalibrate}>
              Recalibrate
            </GazeButton>
            {mode === 'correct' && (
              <GazeButton id="qc-keep" onSelect={onClose}>
                Keep current
              </GazeButton>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
