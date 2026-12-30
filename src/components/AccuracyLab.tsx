import { ArrowLeftRight, ArrowUpDown, Download, FlaskConical, Move, MoveVertical, Trash, X } from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties, type MutableRefObject } from 'react';
import { fixationMetrics, typingMetrics, type FixationSampleRecord, type SelectionEvent } from '../benchmark/metrics';
import type { SelectionDebug } from '../hooks/useDwellSelection';
import type { GazeListener } from '../hooks/useEyeTracking';
import { applySuggestion, WordPredictor } from '../keyboard/wordPrediction';
import type { GazePipeline } from '../tracking/gazePipeline';
import type { Point2 } from '../utils/gazeEstimator';
import { applyKey, createTextState, withText, type KeyAction } from '../utils/keyboard';
import type { TrackingEngine } from '../utils/settings';
import { VirtualKeyboard } from './VirtualKeyboard';
import { WordSuggestions } from './WordSuggestions';
import { normToViewport, viewportSize } from '../utils/coordinates';

/**
 * Hidden developer benchmark. Every scenario runs on the live webcam tracker
 * and stores only what was measured (locally, exportable as JSON).
 */

type ScenarioId = 'S1' | 'S2' | 'S3' | 'S4' | 'S5' | 'S6' | 'S7' | 'S8' | 'S9' | 'S10';

interface FixStep {
  target: Point2;
  instruction: string;
  durationMs: number;
  icon?: 'yaw' | 'pitch' | 'move' | 'depth';
}

type Scenario =
  | { id: ScenarioId; title: string; kind: 'fixation'; steps: FixStep[] }
  | { id: ScenarioId; title: string; kind: 'typing'; phrase: string; suggestions?: boolean }
  | { id: ScenarioId; title: string; kind: 'blink-dwell'; key: string; instruction: string; timeoutMs: number }
  | { id: ScenarioId; title: string; kind: 'idle'; phases: string[]; phaseMs: number };

const SCENARIOS: Scenario[] = [
  {
    id: 'S1',
    title: 'Stationary head',
    kind: 'fixation',
    steps: [
      { target: { x: 0.5, y: 0.5 }, instruction: 'Look at the dot and keep still.', durationMs: 4000 },
      { target: { x: 0.2, y: 0.25 }, instruction: 'Look at the dot and keep still.', durationMs: 4000 },
      { target: { x: 0.8, y: 0.75 }, instruction: 'Look at the dot and keep still.', durationMs: 4000 },
    ],
  },
  {
    id: 'S2',
    title: 'Moderate head movement',
    kind: 'fixation',
    steps: [
      { target: { x: 0.5, y: 0.55 }, instruction: 'Keep looking at the dot while slowly turning your head left and right.', durationMs: 7000, icon: 'yaw' },
      { target: { x: 0.5, y: 0.55 }, instruction: 'Keep looking at the dot while slowly nodding up and down.', durationMs: 7000, icon: 'pitch' },
      { target: { x: 0.5, y: 0.55 }, instruction: 'Keep looking at the dot while moving your head sideways.', durationMs: 7000, icon: 'move' },
    ],
  },
  { id: 'S3', title: 'Blink while dwelling', kind: 'blink-dwell', key: 'h', instruction: 'Look at the letter H and blink naturally 2–3 times while it fills.', timeoutMs: 15000 },
  {
    id: 'S4',
    title: 'Repeated blinking',
    kind: 'idle',
    phases: ['Look at the dot and blink repeatedly (normal blinks).', 'Keep looking at the dot and blink quickly several times.'],
    phaseMs: 6000,
  },
  {
    id: 'S5',
    title: 'Extended eye closure',
    kind: 'idle',
    phases: ['Look at the dot, then close your eyes for about 2 seconds.', 'Open your eyes, look at the dot, then close them again for about 2 seconds.', 'Open your eyes and look at the dot.'],
    phaseMs: 5000,
  },
  { id: 'S6', title: 'Adjacent letters', kind: 'typing', phrase: 'QWQW ERER ASAS DFDF GHGH NMNM' },
  { id: 'S7', title: 'Words', kind: 'typing', phrase: 'HELLO WORLD BOOK COFFEE PLEASE WATER' },
  {
    id: 'S8',
    title: 'Closer / farther',
    kind: 'fixation',
    steps: [
      { target: { x: 0.5, y: 0.5 }, instruction: 'Keep looking at the dot while slowly leaning about 10 cm closer.', durationMs: 6000, icon: 'depth' },
      { target: { x: 0.5, y: 0.5 }, instruction: 'Keep looking at the dot while slowly leaning about 10 cm back.', durationMs: 6000, icon: 'depth' },
    ],
  },
  { id: 'S9', title: 'Sentences with suggestions', kind: 'typing', phrase: 'THANK YOU I NEED HELP', suggestions: true },
  {
    id: 'S10',
    title: 'Temporary out of frame',
    kind: 'idle',
    phases: ['Look away from the screen.', 'Lean out of the camera view.', 'Cover the camera with your hand.', 'Come back and look at the dot.'],
    phaseMs: 4500,
  },
];

const byId = (id: ScenarioId) => SCENARIOS.find((s) => s.id === id)!;

interface BenchResult {
  id: string;
  scenario: ScenarioId;
  label: string;
  engine: string;
  calibrationMode: string;
  time: string;
  metrics: Record<string, number | string>;
}

const STORE = 'eyechat.bench.v3';
const loadResults = (): BenchResult[] => {
  try {
    const parsed = JSON.parse(localStorage.getItem(STORE) ?? '[]') as BenchResult[];
    return Array.isArray(parsed) ? parsed.filter((r) => r && r.scenario) : [];
  } catch {
    return [];
  }
};

const round = (v: number, d = 1) => Math.round(v * 10 ** d) / 10 ** d;
const ENGINE_LABEL: Record<TrackingEngine, string> = { v5: 'V5', v4: 'V4', v3: 'V3', v2: 'V2', legacy: 'V1' };

interface Props {
  subscribeGaze: (l: GazeListener) => () => void;
  pipelineRef: MutableRefObject<GazePipeline>;
  debugRef: MutableRefObject<SelectionDebug | null>;
  engine: TrackingEngine;
  onEngineChange: (e: TrackingEngine) => void;
  calibrationMode: string;
  calibrationMs: number | null;
  validationErrorPx: number | null;
  calibrated: boolean;
  keySize: { w: number; h: number };
  onClose: () => void;
}

interface Live {
  t0: number | null;
  records: FixationSampleRecord[];
  perStep: ReturnType<typeof fixationMetrics>[];
  events: SelectionEvent[];
  frames: number;
  firstT: number | null;
  lastT: number | null;
  latency: number[];
  blinks0: { blinks: number; extended: number };
  /** Times (ms) when the eyes were in a blink / closure, for attributing selections. */
  blinkUntil: number;
  closedFrames: number;
  suggestionsUsed: number;
}

const freshLive = (): Live => ({
  t0: null,
  records: [],
  perStep: [],
  events: [],
  frames: 0,
  firstT: null,
  lastT: null,
  latency: [],
  blinks0: { blinks: 0, extended: 0 },
  blinkUntil: -Infinity,
  closedFrames: 0,
  suggestionsUsed: 0,
});

/** Selections within this window after a blink/closure ended are attributed to the blink. */
const BLINK_ATTRIBUTION_MS = 250;

export function AccuracyLab({ subscribeGaze, pipelineRef, debugRef, engine, onEngineChange, calibrationMode, calibrationMs, validationErrorPx, calibrated, keySize, onClose }: Props) {
  const [results, setResults] = useState<BenchResult[]>(loadResults);
  const [running, setRunning] = useState<{ id: ScenarioId; step: number } | null>(null);
  const [progress, setProgress] = useState(0);
  /** Instruction step of an 'idle' scenario (kept out of `running` so the subscription is not restarted). */
  const [phase, setPhase] = useState(0);
  const [text, setText] = useState(() => createTextState());
  const [now, setNow] = useState(() => performance.now());
  const live = useRef<Live>(freshLive());
  const predictor = useMemo(() => new WordPredictor({ hinglish: false, personalization: false }), []);

  const common = useCallback((): Record<string, number | string> => {
    const l = live.current;
    const span = l.firstT !== null && l.lastT !== null ? (l.lastT - l.firstT) / 1000 : 0;
    const stats = pipelineRef.current.blinkStats;
    const lat = [...l.latency].sort((a, b) => a - b);
    return {
      fps: span > 0 ? round(l.frames / span) : 0,
      latencyMs: lat.length ? round(lat[Math.floor(lat.length / 2)]) : '—',
      blinksDetected: stats.blinks - l.blinks0.blinks,
      closuresDetected: stats.extended - l.blinks0.extended,
      calibrationSec: calibrationMs !== null ? round(calibrationMs / 1000) : '—',
      validationErrorPx: validationErrorPx !== null ? Math.round(validationErrorPx) : '—',
      keyWidthPx: Math.round(keySize.w),
    };
  }, [pipelineRef, calibrationMs, validationErrorPx, keySize.w]);

  const save = useCallback(
    (id: ScenarioId, metrics: Record<string, number | string>) => {
      const r: BenchResult = {
        id: `${Date.now()}`,
        scenario: id,
        label: `${id} · ${byId(id).title}`,
        engine,
        calibrationMode,
        time: new Date().toISOString(),
        metrics: { ...metrics, ...common() },
      };
      setResults((prev) => {
        const next = [...prev, r];
        try {
          localStorage.setItem(STORE, JSON.stringify(next));
        } catch {
          /* storage full or unavailable */
        }
        return next;
      });
    },
    [engine, calibrationMode, common],
  );

  const start = (id: ScenarioId) => {
    live.current = freshLive();
    const stats = pipelineRef.current.blinkStats;
    live.current.blinks0 = { blinks: stats.blinks, extended: stats.extended };
    setText(createTextState());
    setProgress(0);
    setPhase(0);
    setRunning({ id, step: 0 });
  };

  const finishTyping = useCallback(
    (finalText: string) => {
      if (!running) return;
      const sc = byId(running.id);
      if (sc.kind !== 'typing') return;
      const m = typingMetrics(sc.phrase, finalText, live.current.events);
      save(sc.id, {
        intendedKeyAccuracy: round(m.characterAccuracy, 3),
        characterErrorRate: round(m.characterErrorRate, 3),
        incorrectSelections: m.incorrectSelections,
        adjacentKeyErrors: m.adjacentKeyErrors,
        missedSelections: m.missedSelections,
        accidentalActivations: m.accidentalActivations,
        corrections: m.corrections,
        suggestionsUsed: live.current.suggestionsUsed,
        charsPerMinute: round(m.charsPerMinute),
        wordsPerMinute: round(m.wordsPerMinute, 2),
        durationSec: round(m.durationSec),
        typed: m.typed,
      });
      setRunning(null);
    },
    [running, save],
  );

  // One subscription per running scenario: frame rate, latency, blink timing, fixation records.
  useEffect(() => {
    if (!running) return;
    const sc = byId(running.id);
    const l = live.current;
    l.t0 = null;
    l.records = [];
    return subscribeGaze((g) => {
      l.frames++;
      l.firstT ??= g.t;
      l.lastT = g.t;
      const lat = debugRef.current?.latencyMs;
      if (typeof lat === 'number' && Number.isFinite(lat)) l.latency.push(lat);
      if (g.status === 'blink' || g.status === 'eyes-closed') l.blinkUntil = g.t + BLINK_ATTRIBUTION_MS;
      if (g.status === 'eyes-closed') l.closedFrames++;
      l.t0 ??= g.t;
      const el = g.t - l.t0;

      if (sc.kind === 'idle') {
        const total = sc.phaseMs * sc.phases.length;
        const step = Math.min(Math.floor(el / sc.phaseMs), sc.phases.length - 1);
        setPhase(step);
        setProgress(Math.min(el / total, 1));
        if (el >= total) {
          const n = l.events.length;
          save(sc.id, { unintendedActivations: n, closedFrames: l.closedFrames, result: n === 0 ? 'pass' : 'fail' });
          setRunning(null);
        }
        return;
      }
      if (sc.kind === 'blink-dwell') {
        setProgress(Math.min(el / sc.timeoutMs, 1));
        if (el >= sc.timeoutMs) {
          save(sc.id, { selectedIntended: 0, wrongSelections: l.events.length, blinkAttributedSelections: 0, result: 'timeout' });
          setRunning(null);
        }
        return;
      }
      if (sc.kind !== 'fixation') return;
      const step = sc.steps[running.step];
      const settle = 700;
      if (el > settle) l.records.push({ t: g.t, point: g.point, status: g.status, yaw: g.pose?.yaw, pitch: g.pose?.pitch, tx: g.pose?.tx, tz: g.pose?.tz });
      setProgress(Math.min(el / (step.durationMs + settle), 1));
      if (el < step.durationMs + settle) return;
      const vp = viewportSize();
      const target = normToViewport(step.target, vp);
      l.perStep.push(fixationMetrics(l.records, target, keySize, Math.hypot(vp.width, vp.height)));
      if (running.step + 1 < sc.steps.length) {
        setRunning({ id: sc.id, step: running.step + 1 });
        return;
      }
      const ps = l.perStep;
      const avg = (k: keyof (typeof ps)[number]) => ps.reduce((s, m) => s + (m[k] as number), 0) / ps.length;
      const metrics: Record<string, number | string> = {
        meanErrorPx: round(avg('meanErrorPx')),
        medianErrorPx: round(avg('medianErrorPx')),
        errorPerKeyWidth: round(avg('meanErrorPx') / Math.max(keySize.w, 1), 2),
        normalizedErrorPct: round(avg('normalizedErrorPct'), 2),
        jitterPx: round(avg('stabilityPx')),
        driftPx: round(avg('driftPx')),
        keyHitRate: round(avg('hitRate'), 2),
        validFraction: round(avg('validFraction'), 2),
      };
      if (sc.id === 'S2') {
        metrics.yawRangeDeg = round(ps[0].yawRangeDeg);
        metrics.pitchRangeDeg = round(ps[1]?.pitchRangeDeg ?? 0);
        metrics.txRangeCm = round(ps[2]?.txRangeCm ?? 0);
        metrics.yawErrorPx = round(ps[0].meanErrorPx);
        metrics.pitchErrorPx = round(ps[1]?.meanErrorPx ?? 0);
        metrics.translateErrorPx = round(ps[2]?.meanErrorPx ?? 0);
      }
      if (sc.id === 'S8') metrics.tzRangeCm = round(Math.max(...ps.map((p) => p.tzRangeCm)));
      save(sc.id, metrics);
      setRunning(null);
    });
  }, [running, subscribeGaze, debugRef, keySize, save]);

  const onAction = (a: KeyAction) => {
    if (!running) return;
    const sc = byId(running.id);
    const t = performance.now();
    const ev: SelectionEvent = { t, key: a.type === 'char' ? `char:${a.value}` : a.type };
    if (a.type === 'backspace' && text.text.length) {
      ev.removedChar = text.text.slice(-1).toLowerCase();
      ev.removedIndex = text.text.length - 1;
    }
    live.current.events.push(ev);
    if (sc.kind === 'idle') return; // any activation is unintended
    if (sc.kind === 'blink-dwell') {
      const intended = a.type === 'char' && a.value.toLowerCase() === sc.key;
      save(sc.id, {
        selectedIntended: intended ? 1 : 0,
        wrongSelections: intended ? 0 : 1,
        blinkAttributedSelections: t <= live.current.blinkUntil ? 1 : 0,
        timeToSelectMs: Math.round(t - (live.current.firstT ?? t)),
        result: intended ? 'pass' : 'fail',
      });
      setRunning(null);
      return;
    }
    const next = applyKey(text, a, t);
    setNow(t);
    setText(next);
    if (sc.kind === 'typing' && next.text.toLowerCase().replace(/\s+/g, ' ').trim() === sc.phrase.toLowerCase()) {
      window.setTimeout(() => finishTyping(next.text), 250);
    }
  };

  const onSuggestion = (word: string) => {
    if (!running) return;
    const sc = byId(running.id);
    live.current.suggestionsUsed++;
    live.current.events.push({ t: performance.now(), key: `suggestion:${word}` });
    const next = withText(text, applySuggestion(text.text, word));
    setText(next);
    if (sc.kind === 'typing' && next.text.toLowerCase().replace(/\s+/g, ' ').trim() === sc.phrase.toLowerCase()) {
      window.setTimeout(() => finishTyping(next.text), 250);
    }
  };

  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      if (running) setRunning(null);
      else onClose();
    };
    window.addEventListener('keydown', k);
    return () => window.removeEventListener('keydown', k);
  }, [running, onClose]);

  const exportJson = () => {
    const blob = new Blob([JSON.stringify(results, null, 2)], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `eyechat-benchmark-${new Date().toISOString().slice(0, 19)}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
  };

  const clearResults = () => {
    if (!window.confirm('Delete all stored benchmark results?')) return;
    localStorage.removeItem(STORE);
    setResults([]);
  };

  // ---------- Running views ----------
  if (running) {
    const sc = byId(running.id);
    if (sc.kind === 'fixation') {
      const step = sc.steps[running.step];
      const Icon = step.icon === 'yaw' ? ArrowLeftRight : step.icon === 'pitch' ? ArrowUpDown : step.icon === 'move' ? Move : step.icon === 'depth' ? MoveVertical : null;
      return (
        <div className="calibration lab-run" role="dialog" aria-label="Benchmark running">
          <div className="calibration__hint-line" style={{ top: step.target.y > 0.55 ? '22%' : '68%' }}>
            <span className="lab-run__meta">
              {sc.id} · {sc.title} · {running.step + 1}/{sc.steps.length} · {ENGINE_LABEL[engine]}
            </span>
            {Icon && <Icon size={18} aria-hidden />} {step.instruction}
          </div>
          <div className="calib-target" style={{ left: `${step.target.x * 100}%`, top: `${step.target.y * 100}%`, '--p': progress } as CSSProperties} aria-hidden="true">
            <span className="calib-target__ring" />
            <span className="calib-target__dot" />
          </div>
          <button type="button" className="icon-button calibration__close" onClick={() => setRunning(null)} aria-label="Stop test">
            <X size={20} />
          </button>
        </div>
      );
    }
    const prompt =
      sc.kind === 'typing' ? (
        <>
          <div className="lab-typing__label">
            {sc.id} · {sc.title} · {ENGINE_LABEL[engine]} — type:
          </div>
          <div className="lab-typing__target">{sc.phrase}</div>
          <div className="lab-typing__typed">
            {text.text || <span className="composer__placeholder">…</span>}
            <span className="caret" aria-hidden="true" />
          </div>
        </>
      ) : sc.kind === 'blink-dwell' ? (
        <>
          <div className="lab-typing__label">
            {sc.id} · {sc.title} · {ENGINE_LABEL[engine]}
          </div>
          <div className="lab-typing__target">{sc.instruction}</div>
          <div className="lab-typing__typed">A blink must never select a different key or type twice.</div>
        </>
      ) : (
        <>
          <div className="lab-typing__label">
            {sc.id} · {sc.title} — step {phase + 1}/{sc.phases.length}
          </div>
          <div className="lab-typing__target">{sc.phases[phase]}</div>
          <div className="lab-dot" aria-hidden="true" style={{ '--p': progress } as CSSProperties}>
            <span className="calib-target__ring" />
            <span className="calib-target__dot" />
          </div>
          <div className="lab-typing__typed">Unintended activations: {live.current.events.length}</div>
        </>
      );
    return (
      <div className="lab-typing" role="dialog" aria-label="Benchmark running">
        <div className="lab-typing__head">
          {prompt}
          <div className="lab-typing__buttons">
            {sc.kind === 'typing' && (
              <button type="button" className="button" onClick={() => finishTyping(text.text)}>
                Finish
              </button>
            )}
            <button type="button" className="button button--quiet" onClick={() => setRunning(null)}>
              Cancel
            </button>
          </div>
        </div>
        {sc.kind === 'typing' && sc.suggestions && <WordSuggestions suggestions={predictor.suggest(text.text, 3)} onSelect={onSuggestion} idPrefix="lab-" />}
        <VirtualKeyboard state={text} onAction={onAction} speaking={false} now={now} idPrefix="lab-" />
      </div>
    );
  }

  // ---------- Menu + results ----------
  const latest = (id: ScenarioId, eng: string) => [...results].reverse().find((r) => r.scenario === id && r.engine === eng);
  const compareKeys: Record<ScenarioId, string[]> = {
    S1: ['meanErrorPx', 'errorPerKeyWidth', 'jitterPx', 'keyHitRate', 'fps', 'latencyMs'],
    S2: ['meanErrorPx', 'yawErrorPx', 'pitchErrorPx', 'translateErrorPx', 'yawRangeDeg', 'pitchRangeDeg'],
    S3: ['selectedIntended', 'wrongSelections', 'blinkAttributedSelections', 'blinksDetected'],
    S4: ['unintendedActivations', 'blinksDetected'],
    S5: ['unintendedActivations', 'closuresDetected'],
    S6: ['intendedKeyAccuracy', 'adjacentKeyErrors', 'characterErrorRate'],
    S7: ['intendedKeyAccuracy', 'missedSelections', 'incorrectSelections', 'wordsPerMinute'],
    S8: ['meanErrorPx', 'errorPerKeyWidth', 'tzRangeCm'],
    S9: ['intendedKeyAccuracy', 'suggestionsUsed', 'wordsPerMinute'],
    S10: ['unintendedActivations'],
  };
  const engines: TrackingEngine[] = ['v5', 'v4', 'v3', 'v2', 'legacy'];

  return (
    <div className="lab" role="dialog" aria-modal="true" aria-label="Developer benchmark">
      <div className="lab__head">
        <h2>
          <FlaskConical size={20} aria-hidden /> Developer benchmark
        </h2>
        <div className="segmented" role="radiogroup" aria-label="Engine under test">
          {engines.map((e) => (
            <button key={e} type="button" role="radio" aria-checked={engine === e} onClick={() => onEngineChange(e)}>
              {ENGINE_LABEL[e]}
            </button>
          ))}
        </div>
        <button type="button" className="icon-button" onClick={onClose} aria-label="Close benchmark">
          <X size={18} />
        </button>
      </div>
      <p className="lab__note">
        Runs on the live webcam tracker with the current calibration ({calibrated ? calibrationMode : 'not calibrated'}
        {calibrationMs !== null ? `, ${(calibrationMs / 1000).toFixed(1)} s` : ''}). To compare engines, run the same scenarios under V3, V2 and V1 in one session with the
        same person, camera, lighting and window size. The calibration is shared, so differences come from filtering, blink handling and selection. Mouse input is never
        valid evidence.
      </p>
      {!calibrated && <p className="lab__warn">Calibrate eye tracking first — the scenarios need real gaze data.</p>}

      <div className="lab__tests">
        {SCENARIOS.map((s) => (
          <button key={s.id} type="button" className="button" disabled={!calibrated} onClick={() => start(s.id)}>
            <span className="lab__id">{s.id}</span> {s.title}
          </button>
        ))}
      </div>

      <h3>Latest results by engine</h3>
      <div className="lab__table-wrap">
        <table className="lab__table">
          <thead>
            <tr>
              <th>Scenario</th>
              <th>Metric</th>
              {engines.map((e) => (
                <th key={e}>{ENGINE_LABEL[e]}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {SCENARIOS.flatMap((s) => {
              const rs = engines.map((e) => latest(s.id, e));
              if (rs.every((r) => !r)) return [];
              return compareKeys[s.id].map((k, i) => (
                <tr key={`${s.id}-${k}`}>
                  <td>{i === 0 ? `${s.id} · ${s.title}` : ''}</td>
                  <td>{k}</td>
                  {rs.map((r, j) => (
                    <td key={j}>{r?.metrics[k] ?? '—'}</td>
                  ))}
                </tr>
              ));
            })}
          </tbody>
        </table>
        {results.length === 0 && <p className="lab__note">No results yet.</p>}
      </div>
      <div className="lab__footer">
        <button type="button" className="button" onClick={exportJson} disabled={!results.length}>
          <Download size={16} aria-hidden /> Export JSON ({results.length})
        </button>
        <button type="button" className="button button--quiet" onClick={clearResults} disabled={!results.length}>
          <Trash size={16} aria-hidden /> Clear results
        </button>
      </div>
    </div>
  );
}
