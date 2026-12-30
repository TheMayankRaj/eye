import { RotateCcw, X } from 'lucide-react';
import { useCallback, useEffect, useRef, useState, type CSSProperties } from 'react';
import { SESSION_INSTRUCTION, type CalibrationStep, type GazeCalibration, type Rect } from '../calibration/calibrationEngine';
import { CalibrationRunner, type RunnerResult } from '../calibration/calibrationRunner';
import type { KeySize, QualityReport } from '../calibration/calibrationValidator';
import type { FrameListener } from '../tracking/eyeTracker';
import { RunningMedian } from '../tracking/trackingConfidence';
import { CalibrationQualityReport } from './CalibrationQualityReport';
import { FaceGuide, type GuideReading } from './FaceGuide';
import { viewportSize } from '../utils/coordinates';
import type { KeyRectN } from '../calibration/keyboardCalibration';

/** Face must be well positioned this long before calibration starts automatically. */
const AUTO_START_MS = 1200;

export type CalibrationPhase = 'guide' | 'run' | 'fitting' | 'result' | 'failed';

interface Props {
  subscribe: (l: FrameListener) => () => void;
  mode: 'keyboard' | 'fast' | 'precision';
  onModeChange: (m: 'keyboard' | 'fast' | 'precision') => void;
  keyboardRect: Rect | null;
  /** Real key rectangles (normalised) for keyboard calibration. */
  keys: KeyRectN[];
  keySize: KeySize;
  onFitted: (cal: GazeCalibration) => void;
  onAccept: (cal: GazeCalibration, report: QualityReport, result: RunnerResult) => void;
  onRecommendation: (r: 'large-keys') => void;
  onCancel: () => void;
  onPhaseChange?: (phase: CalibrationPhase) => void;
}

const viewport = viewportSize;

/**
 * Fast, automatic calibration: a single dot glides between targets and moves on
 * by itself as soon as enough steady samples have been collected.
 */
export function Calibration({ subscribe, mode, onModeChange, keyboardRect, keys, keySize, onFitted, onAccept, onRecommendation, onCancel, onPhaseChange }: Props) {
  const [phase, setPhase] = useState<CalibrationPhase>('guide');
  const [step, setStep] = useState<CalibrationStep | null>(null);
  const [counts, setCounts] = useState({ done: 0, total: 1 });
  const [progress, setProgress] = useState(0);
  const [warning, setWarning] = useState<string | null>(null);
  const [ready, setReady] = useState(false);
  const [result, setResult] = useState<RunnerResult | null>(null);
  const [failure, setFailure] = useState<string | null>(null);

  const s = useRef({
    phase: 'guide' as CalibrationPhase,
    runner: null as CalibrationRunner | null,
    readySince: null as number | null,
    lastUi: 0,
    done: 0,
    openL: new RunningMedian(90),
    openR: new RunningMedian(90),
  });

  const setPhaseBoth = useCallback((p: CalibrationPhase) => {
    s.current.phase = p;
    setPhase(p);
  }, []);

  const begin = useCallback(() => {
    const st = s.current;
    st.runner = new CalibrationRunner({
      mode,
      keyboard: keyboardRect,
      keys,
      viewport: viewport(),
      keySize,
      baselines: { left: st.openL.get(), right: st.openR.get() },
    });
    st.done = 0;
    setResult(null);
    setFailure(null);
    setStep(st.runner.step);
    setCounts({ done: 0, total: st.runner.plannedSteps });
    setProgress(0);
    setWarning(null);
    setPhaseBoth('run');
  }, [mode, keyboardRect, keys, keySize, setPhaseBoth]);

  const restart = useCallback(() => {
    s.current.readySince = null;
    begin();
  }, [begin]);

  useEffect(() => onPhaseChange?.(phase), [phase, onPhaseChange]);

  useEffect(() => {
    return subscribe((frame) => {
      const st = s.current;
      const f = frame.frame;
      if (st.phase === 'guide') {
        if (f?.left && f.blink && (f.blink.left ?? 0) < 0.3) st.openL.push(f.left.openness);
        if (f?.right && f.blink && (f.blink.right ?? 0) < 0.3) st.openR.push(f.right.openness);
        return;
      }
      if (st.phase !== 'run' || !st.runner) return;
      const runner = st.runner;
      const upd = runner.push(f, frame.t);
      if (upd.stepChanged) {
        st.done++;
        setStep(runner.step);
        setCounts({ done: st.done, total: Math.max(runner.plannedSteps, st.done + 1) });
        setProgress(0);
        setWarning(null);
      } else if (frame.t - st.lastUi > 50) {
        st.lastUi = frame.t;
        setProgress(upd.progress);
        setWarning(upd.warning);
      }
      if (runner.phase === 'fitting') {
        setPhaseBoth('fitting');
        // Let the UI paint before model selection runs.
        window.setTimeout(() => {
          runner.fit();
          if (runner.phase === 'failed') {
            setFailure(runner.failure);
            setPhaseBoth('failed');
            return;
          }
          if (runner.calibration) onFitted(runner.calibration);
          setStep(runner.step);
          setPhaseBoth('run');
        }, 16);
      } else if (runner.phase === 'done' && runner.result) {
        setStep(null);
        setResult(runner.result);
        setPhaseBoth('result');
      } else if (runner.phase === 'failed') {
        setFailure(runner.failure);
        setPhaseBoth('failed');
      }
    });
  }, [subscribe, onFitted, setPhaseBoth]);

  const onGuide = useCallback(
    (r: GuideReading) => {
      const st = s.current;
      if (st.phase !== 'guide') return;
      const now = performance.now();
      if (r.state === 'ready') {
        st.readySince ??= now;
        if (now - st.readySince >= AUTO_START_MS) begin();
      } else st.readySince = null;
      setReady((prev) => (prev === (r.state === 'ready') ? prev : r.state === 'ready'));
    },
    [begin],
  );

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onCancel();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onCancel]);

  const motion = step && step.session !== 'neutral';
  const overall = Math.min((counts.done + progress) / Math.max(counts.total, 1), 1);

  return (
    <div className="calibration" role="dialog" aria-modal="true" aria-label="Gaze calibration" data-phase={phase} data-keyboard={mode === 'keyboard' && keys.length > 0 ? 'true' : undefined}>
      {phase !== 'result' && (
        <button type="button" className="icon-button calibration__close" onClick={onCancel} aria-label="Cancel calibration (Esc)">
          <X size={20} />
        </button>
      )}

      {phase === 'guide' && (
        <div className="calibration__intro">
          <FaceGuide subscribe={subscribe} onChange={onGuide} />
          <h2 className="calibration__title">Follow the dot with your eyes.</h2>
          <p className="calibration__sub">{ready ? 'Starting…' : 'Calibration starts automatically when your face is in position.'}</p>
          <div className="calibration__links">
            <button type="button" className="text-button" onClick={begin}>
              Start now
            </button>
            <span aria-hidden="true">·</span>
            <button type="button" className="text-button" onClick={() => onModeChange(mode === 'precision' ? 'keyboard' : 'precision')}>
              {mode === 'precision' ? 'Use keyboard calibration (≈ 10 s)' : 'Use extended calibration (≈ 2 min)'}
            </button>
          </div>
        </div>
      )}

      {(phase === 'run' || phase === 'fitting') && step && (
        <>
          <div
            className="calib-target"
            data-validate={step.purpose === 'validate'}
            data-motion={motion || undefined}
            style={{ left: `${step.target.x * 100}%`, top: `${step.target.y * 100}%`, '--p': progress } as CSSProperties}
            aria-hidden="true"
          >
            <span className="calib-target__ring" />
            <span className="calib-target__dot" />
          </div>
          {(motion || warning) && (
            <div className="calibration__hint-line" style={{ top: step.target.y > 0.55 ? '22%' : '70%' }} aria-live="polite">
              {motion ? SESSION_INSTRUCTION[step.session] : warning}
            </div>
          )}
        </>
      )}

      {(phase === 'run' || phase === 'fitting') && (
        <div className="calibration__bar" role="progressbar" aria-label="Calibration progress" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(overall * 100)}>
          <span style={{ transform: `scaleX(${overall})` }} />
        </div>
      )}

      {phase === 'result' && result && (
        <CalibrationQualityReport
          result={result}
          keySize={keySize}
          onAccept={() => onAccept(result.calibration, result.report, result)}
          onRecalibrate={restart}
          onExtended={
            mode !== 'precision'
              ? () => {
                  onModeChange('precision');
                  s.current.readySince = null;
                  setPhaseBoth('guide');
                }
              : null
          }
          onRecommendation={onRecommendation}
          onExport={() => {
            const rec = s.current.runner?.exportSession({ userAgent: navigator.userAgent, dpr: window.devicePixelRatio || 1 });
            if (!rec) return;
            const url = URL.createObjectURL(new Blob([JSON.stringify(rec)], { type: 'application/json' }));
            const a = document.createElement('a');
            a.href = url;
            a.download = `eyechat-calibration-${rec.createdAt.replace(/[:.]/g, '-')}.json`;
            a.click();
            window.setTimeout(() => URL.revokeObjectURL(url), 1000);
          }}
        />
      )}

      {phase === 'failed' && (
        <div className="sheet">
          <h2>Calibration didn’t finish</h2>
          <p className="sheet__text">{failure}</p>
          <p className="sheet__muted">Make sure your face is evenly lit and both eyes are visible, then try again.</p>
          <div className="sheet__actions">
            <button type="button" className="button button--primary" onClick={restart}>
              <RotateCcw size={18} aria-hidden /> Try again
            </button>
            <button type="button" className="button" onClick={onCancel}>
              Cancel
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
