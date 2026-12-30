/**
 * Gaze Lab — V5 accuracy laboratory and guided benchmark on the REAL full
 * keyboard and the REAL webcam (developer mode, spec §17–§18).
 *
 * Markers (full-viewport canvas in CSS px, never intercepts input):
 *   white ring = prompted target   red dot = raw gaze   blue dot = filtered gaze
 *   amber box  = classifier candidate                  green box = dwell target
 *
 * Blocks: letters A–Z × N (+ digits), neighbouring-key transitions, distant
 * transitions, the spec phrases (repeated letters included), suggestion cards.
 * Conditions are recorded per run: head still / moving moderately / blinking
 * naturally, so head-motion and blink effects can be compared across runs.
 *
 * Dry run: every commit is captured, nothing is typed. Each prompt records the
 * raw / filtered / highlighted / committed key, so a failure is attributed to
 * estimation, filtering, target recognition or dwell (§17). The OLD selection
 * engines (V4, V3) are replayed on the same gaze samples in parallel ("shadow"),
 * so old and new are compared under identical conditions.
 *
 * Results stay in this browser (LocalStorage, last 30 runs) and can be exported
 * as JSON. Nothing is uploaded.
 */
import { Download, FlaskConical, Play, Square, X } from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState, type MutableRefObject } from 'react';
import {
  keyAt,
  promptOrder,
  recommendKeyboard,
  STAGE_LABEL,
  summarise,
  TRANSITION_PAIRS,
  type FailureStage,
  type KeyboardAdvice,
  type LabKey,
  type LabSummary,
  type LabTrial,
} from '../benchmark/gazeLabAnalysis';
import type { GazeCalibration } from '../calibration/calibrationEngine';
import { SelectionEngine, staticTargets, type SelectionOutput, type SelectionSample } from '../interaction/selectionEngine';
import { DEFAULT_ZOOM } from '../keyboard/keyboardZoom';
import { DEFAULT_FIXATION } from '../tracking/fixationDetector';
import { EngineComparison } from './EngineComparison';
import type { GazeListener } from '../hooks/useEyeTracking';
import { canvasBackingSize, viewportSize } from '../utils/coordinates';
import type { Point2 } from '../utils/gazeEstimator';

const STORE_KEY = 'eyechat.gazelab.v5';
const TRIAL_TIMEOUT_MS = 7000;
/** Window before the end of a trial used for the stage medians and error samples. */
const WINDOW_MS = 700;
/** A blink within this long before a commit counts as "during the dwell". */
const DWELL_BLINK_WINDOW_MS = 1600;
const BLOCKING = new Set(['out-of-range', 'off-screen', 'low-confidence', 'uncalibrated', 'no-eyes']);

export const PHRASES = ['HELLO', 'WORLD', 'GOOD MORNING', 'HOW ARE YOU', 'I NEED WATER', 'PLEASE HELP ME', 'THANK YOU'];
export const DISTANT_PAIRS: Array<[string, string]> = [
  ['Q', 'M'],
  ['P', 'Z'],
  ['1', 'B'],
  ['0', 'A'],
  ['L', 'Q'],
  ['Z', 'O'],
];

interface Props {
  subscribeGaze: (l: GazeListener) => () => void;
  outputRef: MutableRefObject<SelectionOutput | null>;
  interceptRef: MutableRefObject<((id: string) => boolean) | null>;
  engine: string;
  calibration: GazeCalibration | null;
  calibrationMs: number | null;
  appearanceStatus: string;
  onApplyRecommendation: (mode: KeyboardAdvice) => void;
  onClose: () => void;
}

type Mode = 'watch' | 'letters' | 'neighbours' | 'distant' | 'phrases' | 'suggestions' | 'engines';
type Condition = 'still' | 'moving' | 'blinking';

const MODE_LABEL: Record<Mode, string> = {
  watch: 'Watch',
  letters: 'Letters',
  neighbours: 'Neighbours',
  distant: 'Distant',
  phrases: 'Phrases',
  suggestions: 'Suggestions',
  engines: 'Engines',
};
const CONDITION_LABEL: Record<Condition, string> = {
  still: 'Head still',
  moving: 'Move head gently',
  blinking: 'Blink naturally',
};
const CONDITION_HINT: Record<Condition, string> = {
  still: 'Keep your head still.',
  moving: 'Keep moving your head gently (turn, nod, lean) while you look at each key.',
  blinking: 'Blink as often as feels natural — do not hold blinks back.',
};

interface Frame {
  t: number;
  raw: Point2 | null;
  filtered: Point2 | null;
  focus: string | null;
  blink: boolean;
}

interface Prompt {
  id: string;
  label: string;
  hint?: string;
  block: string;
}

interface StoredRun {
  at: string;
  mode: Mode;
  condition: Condition;
  engine: string;
  calibration: string;
  calibrationMs: number | null;
  gazeEngine: string;
  viewport: { width: number; height: number };
  accidental: number;
  trials: LabTrial[];
  summary: LabSummary;
}

const charId = (c: string) => (c === ' ' ? 'kb-space' : `kb-char-${c.toLowerCase().codePointAt(0)}`);

/** Every gaze target on screen (keys + suggestion cards + buttons), CSS viewport px. */
function readTargets(): LabKey[] {
  const out: LabKey[] = [];
  document.querySelectorAll<HTMLElement>('[data-gaze-id]').forEach((el) => {
    const r = el.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return;
    const id = el.dataset.gazeId!;
    const label = id === 'kb-space' ? '␣' : id.startsWith('sugg-') ? `card ${Number(id.slice(5)) + 1}` : (el.textContent ?? '').trim().toUpperCase() || id;
    out.push({ id, label, left: r.left, top: r.top, width: r.width, height: r.height });
  });
  return out;
}
const isKeyboardTarget = (k: LabKey) => k.id.startsWith('kb-char-') || k.id === 'kb-space' || k.id.startsWith('sugg-');

const med = (v: number[]) => {
  const s = [...v].sort((a, b) => a - b);
  return s.length ? s[s.length >> 1] : NaN;
};
const medianPoint = (ps: Point2[]): Point2 | null => (ps.length ? { x: med(ps.map((p) => p.x)), y: med(ps.map((p) => p.y)) } : null);
const modeOf = <T,>(v: T[]): T | null => {
  const c = new Map<T, number>();
  v.forEach((x) => c.set(x, (c.get(x) ?? 0) + 1));
  let best: T | null = null;
  let n = 0;
  c.forEach((k, x) => {
    if (k > n) {
      n = k;
      best = x;
    }
  });
  return best;
};
const f0 = (v: number | null | undefined) => (v === null || v === undefined || !Number.isFinite(v) ? '—' : Math.round(v).toString());
const f2 = (v: number | null | undefined) => (v === null || v === undefined || !Number.isFinite(v) ? '—' : v.toFixed(2));
const deg = (rad: number | undefined) => (rad === undefined ? '—' : `${((rad * 180) / Math.PI).toFixed(1)}°`);
const pct = (v: number) => `${(v * 100).toFixed(0)} %`;

/** Build the prompt list for a block. */
function buildPrompts(m: Mode, reps: number, digits: boolean): Prompt[] {
  const P = (c: string, block: string, hint?: string): Prompt => ({ id: charId(c), label: c === ' ' ? 'Space' : c, block, hint });
  switch (m) {
    case 'letters': {
      const letters = promptOrder('ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split(''), reps).map((c) => P(c, 'letters'));
      const nums = digits ? promptOrder('0123456789'.split(''), 1).map((c) => P(c, 'digits')) : [];
      return [...letters, ...nums];
    }
    case 'neighbours':
      return TRANSITION_PAIRS.flatMap(([a, b]) => Array.from({ length: 2 * reps }, (_, i) => P(i % 2 ? b : a, 'neighbours')));
    case 'distant':
      return DISTANT_PAIRS.flatMap(([a, b]) => Array.from({ length: 2 * reps }, (_, i) => P(i % 2 ? b : a, 'distant')));
    case 'phrases':
      return PHRASES.flatMap((ph) =>
        [...ph].map((c, i) => P(c, 'phrase', `${ph.slice(0, i)}▸${ph.slice(i)}${i > 0 && ph[i - 1] === c ? ' · same letter again: look away, then back' : ''}`)),
      );
    case 'suggestions':
      return promptOrder(['0', '1', '2'], 3 * reps).map((i) => ({ id: `sugg-${i}`, label: `suggestion ${Number(i) + 1}`, block: 'suggestions' }));
    default:
      return [];
  }
}

export function GazeLab({ subscribeGaze, outputRef, interceptRef, engine, calibration, calibrationMs, appearanceStatus, onApplyRecommendation, onClose }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const panelRef = useRef<HTMLPreElement>(null);
  const [labMode, setLabMode] = useState<Mode>('watch');
  const [condition, setCondition] = useState<Condition>('still');
  const [reps, setReps] = useState(2);
  const [digits, setDigits] = useState(true);
  const [running, setRunning] = useState(false);
  const [prompt, setPrompt] = useState<(Prompt & { i: number; n: number }) | null>(null);
  const [result, setResult] = useState<StoredRun | null>(null);
  const [history, setHistory] = useState<StoredRun[]>(() => {
    try {
      return JSON.parse(localStorage.getItem(STORE_KEY) ?? '[]') as StoredRun[];
    } catch {
      return [];
    }
  });
  const [lastCommit, setLastCommit] = useState<string | null>(null);

  const st = useRef({
    keys: [] as LabKey[],
    frames: [] as Frame[],
    lastSample: null as Parameters<GazeListener>[0] | null,
    lastFrame: null as Parameters<GazeListener>[1] | null,
    target: null as LabKey | null,
    block: '',
    trialStart: 0,
    committed: null as string | null,
    committedAt: 0,
    shadowCommitted: {} as Record<string, string | null>,
    queue: [] as Prompt[],
    index: 0,
    trials: [] as LabTrial[],
    gapUntil: 0,
    gapMs: 600,
    blinks: 0,
    blinkTimes: [] as number[],
    wasBlink: false,
    lastCommit: null as string | null,
    accidental: 0,
    shadow: {
      V4: new SelectionEngine({ engine: 'v4', dwell: {}, scoring: {}, fixation: DEFAULT_FIXATION, zoom: { ...DEFAULT_ZOOM, enabled: false }, snapToItem: true }),
      // V3 as shipped used zoom; V5 shows no zoom view, so V3 is replayed without it.
      V3: new SelectionEngine({ engine: 'v3', dwell: {}, scoring: {}, fixation: DEFAULT_FIXATION, zoom: { ...DEFAULT_ZOOM, enabled: false }, snapToItem: true }),
    } as Record<string, SelectionEngine>,
    provider: staticTargets([]),
  });

  // Dry run: every commit of the live (V5) engine is captured while the lab is open.
  useEffect(() => {
    interceptRef.current = (id) => {
      const s = st.current;
      s.lastCommit = id;
      const now = performance.now();
      if (s.target && now >= s.gapUntil && s.committed === null) {
        s.committed = id;
        s.committedAt = now;
      } else if (s.target && now < s.gapUntil) {
        s.accidental++; // a commit between prompts (the user was moving to the next key)
      }
      setLastCommit(id);
      return true;
    };
    return () => {
      interceptRef.current = null;
    };
  }, [interceptRef]);

  // Target rectangles (CSS viewport px), refreshed on resize.
  useEffect(() => {
    const read = () => {
      const s = st.current;
      s.keys = readTargets();
      s.provider = staticTargets(s.keys.map((k) => ({ id: k.id, left: k.left, top: k.top, width: k.width, height: k.height })));
    };
    read();
    window.addEventListener('resize', read);
    return () => window.removeEventListener('resize', read);
  }, []);

  // Gaze samples: record frames and drive the shadow (old) selection engines on the same stream.
  useEffect(
    () =>
      subscribeGaze((g, frame) => {
        const s = st.current;
        s.lastSample = g;
        s.lastFrame = frame;
        const blink = g.status === 'blink' || g.status === 'eyes-closed';
        if (blink && !s.wasBlink) {
          s.blinks++;
          s.blinkTimes.push(g.t);
          if (s.blinkTimes.length > 50) s.blinkTimes.shift();
        }
        s.wasBlink = blink;
        s.frames.push({ t: g.t, raw: g.raw, filtered: g.point, focus: outputRef.current?.focusId ?? null, blink });
        if (s.frames.length > 900) s.frames.splice(0, s.frames.length - 900);
        if (g.status === 'no-face') return;
        const sample: SelectionSample = {
          source: 'eye',
          t: g.t,
          captureT: g.captureT,
          point: g.point,
          raw: g.raw,
          confidence: g.confidence,
          fixation: g.fixation,
          blocked: BLOCKING.has(g.status),
          paused: g.status !== 'ok',
          blink: g.status === 'blink',
          closed: g.status === 'eyes-closed',
        };
        const vp = viewportSize();
        const now = performance.now();
        for (const [name, eng] of Object.entries(s.shadow)) {
          const out = eng.update(sample, s.provider, vp, now);
          if (out.selected && s.target && now >= s.gapUntil && !(name in s.shadowCommitted)) s.shadowCommitted[name] = out.selected;
        }
      }),
    [subscribeGaze, outputRef],
  );

  const finish = useCallback(
    (m: Mode, cond: Condition) => {
      const s = st.current;
      s.target = null;
      setRunning(false);
      setPrompt(null);
      if (!s.trials.length) return;
      const keys = s.keys.filter(isKeyboardTarget);
      const summary = summarise(s.trials, keys);
      const run: StoredRun = {
        at: new Date().toISOString(),
        mode: m,
        condition: cond,
        engine,
        calibration: calibration ? `${calibration.mode}, ${calibration.targetCount} targets` : 'not calibrated',
        calibrationMs,
        gazeEngine: calibration?.engines?.chosen ?? 'landmark',
        viewport: viewportSize(),
        accidental: s.accidental,
        trials: s.trials,
        summary,
      };
      setResult(run);
      setHistory((h) => {
        const next = [...h, run].slice(-30);
        try {
          localStorage.setItem(STORE_KEY, JSON.stringify(next));
        } catch {
          /* storage full or unavailable */
        }
        return next;
      });
    },
    [engine, calibration, calibrationMs],
  );

  const next = useCallback(() => {
    const s = st.current;
    if (s.index >= s.queue.length) return false;
    const p = s.queue[s.index];
    s.target = s.keys.find((k) => k.id === p.id) ?? null;
    s.block = p.block;
    s.committed = null;
    s.shadowCommitted = {};
    s.blinks = 0;
    s.gapUntil = performance.now() + (s.index === 0 ? 500 : s.gapMs);
    s.trialStart = s.gapUntil;
    setPrompt({ ...p, i: s.index + 1, n: s.queue.length });
    return true;
  }, []);

  const start = useCallback(
    (m: Mode) => {
      const s = st.current;
      s.keys = readTargets();
      s.provider = staticTargets(s.keys.map((k) => ({ id: k.id, left: k.left, top: k.top, width: k.width, height: k.height })));
      const queue = buildPrompts(m, reps, digits).filter((p) => s.keys.some((k) => k.id === p.id));
      if (queue.length < 5) {
        setResult(null);
        setPrompt({ id: '', label: 'The keyboard or suggestion cards are not on screen', block: '', i: 0, n: 0 });
        return;
      }
      Object.values(s.shadow).forEach((e) => e.reset());
      s.trials = [];
      s.index = 0;
      s.accidental = 0;
      s.queue = queue;
      s.gapMs = m === 'phrases' ? 350 : m === 'neighbours' || m === 'distant' ? 300 : 600;
      setResult(null);
      setRunning(true);
      next();
    },
    [reps, digits, next],
  );

  const stop = useCallback(() => finish(labMode, condition), [finish, labMode, condition]);

  // Trial bookkeeping + markers + data panel, every animation frame (no React re-render).
  useEffect(() => {
    let raf = 0;
    const loop = () => {
      raf = requestAnimationFrame(loop);
      const s = st.current;
      const now = performance.now();
      const out = outputRef.current;

      // ---- Trial end: every engine (live + shadows) has committed, or the timeout ----
      if (running && s.target && now >= s.gapUntil) {
        const timedOut = now - s.trialStart > TRIAL_TIMEOUT_MS;
        const shadowsDone = Object.keys(s.shadow).every((k) => k in s.shadowCommitted);
        // Let the old engines finish for up to 1.5 s after the live commit (fair comparison).
        const liveDone = s.committed !== null && (shadowsDone || now - s.committedAt > 1500);
        if (liveDone || timedOut) {
          const end = s.committed !== null ? s.committedAt : now;
          const win = s.frames.filter((f) => f.t >= end - WINDOW_MS && f.t <= end && !f.blink);
          const raws = win.map((f) => f.raw).filter((p): p is Point2 => p !== null);
          const raw = medianPoint(raws);
          const filtered = medianPoint(win.map((f) => f.filtered).filter((p): p is Point2 => p !== null));
          const keys = s.keys.filter(isKeyboardTarget);
          const c = { x: s.target.left + s.target.width / 2, y: s.target.top + s.target.height / 2 };
          s.trials.push({
            target: s.target,
            raw,
            filtered,
            rawKey: keyAt(keys, raw),
            filteredKey: keyAt(keys, filtered),
            highlighted: modeOf(win.map((f) => f.focus).filter((x): x is string => x !== null && keys.some((k) => k.id === x))),
            committed: s.committed,
            ms: end - s.trialStart,
            blinks: s.blinks,
            errorsPx: raws.map((p) => Math.hypot(p.x - c.x, p.y - c.y)),
            blinkDuringDwell: s.committed !== null && s.blinkTimes.some((bt) => bt >= s.committedAt - DWELL_BLINK_WINDOW_MS && bt <= s.committedAt),
            shadow: Object.fromEntries(Object.keys(s.shadow).map((k) => [k, s.shadowCommitted[k] ?? null])),
            block: s.block,
          });
          s.index++;
          if (!next()) finish(labMode, condition);
        }
      }

      // ---- Markers (CSS px; DPR only for the backing store) ----
      const cv = canvasRef.current;
      const ctx = cv?.getContext('2d');
      if (cv && ctx) {
        const vp = viewportSize();
        const dpr = window.devicePixelRatio || 1;
        const size = canvasBackingSize(vp, dpr);
        if (cv.width !== size.width || cv.height !== size.height) {
          cv.width = size.width;
          cv.height = size.height;
        }
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, vp.width, vp.height);
        const g = s.lastSample;
        if (s.target) {
          ctx.strokeStyle = '#ffffff';
          ctx.lineWidth = 3;
          ctx.beginPath();
          ctx.arc(s.target.left + s.target.width / 2, s.target.top + s.target.height / 2, Math.min(s.target.width, s.target.height) * 0.42, 0, Math.PI * 2);
          ctx.stroke();
        }
        const box = (id: string | null | undefined, color: string, inset: number) => {
          if (!id) return;
          const k = s.keys.find((x) => x.id === id);
          if (!k) return;
          ctx.strokeStyle = color;
          ctx.lineWidth = 3;
          ctx.strokeRect(k.left + inset, k.top + inset, k.width - 2 * inset, k.height - 2 * inset);
        };
        box(out?.debug.candidateId, 'rgba(242, 200, 121, 0.9)', 6);
        box(out?.focusId, '#46d37e', 1.5);
        const dot = (p: Point2 | null | undefined, color: string, r: number) => {
          if (!p) return;
          ctx.fillStyle = color;
          ctx.beginPath();
          ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
          ctx.fill();
        };
        dot(g?.raw, 'rgba(255, 80, 80, 0.9)', 5);
        dot(g?.point, 'rgba(80, 150, 255, 0.95)', 7);
      }

      // ---- Data panel ----
      const panel = panelRef.current;
      if (panel) {
        const g = s.lastSample;
        const fr = s.lastFrame;
        const f = fr?.frame;
        const d = out?.debug;
        const eye = (e: { h: number; v: number; openness: number } | null | undefined) => (e ? `h ${f2(e.h)} v ${f2(e.v)} open ${f2(e.openness)}` : '—');
        const tgt = s.target ? `${s.target.label} @ ${f0(s.target.left + s.target.width / 2)}, ${f0(s.target.top + s.target.height / 2)}` : '—';
        const label = (id: string | null | undefined) => (id ? (s.keys.find((k) => k.id === id)?.label ?? id) : '—');
        panel.textContent = [
          `target      ${tgt}`,
          `raw         ${f0(g?.raw?.x)}, ${f0(g?.raw?.y)}   filtered ${f0(g?.point?.x)}, ${f0(g?.point?.y)}   source ${g?.used ?? '—'}`,
          `candidate   ${label(d?.candidateId)} · zone ${d?.zone ?? '—'} · evidence ${d?.advance ? 'yes' : 'no'} · σ ${f0(d?.sigmaPx)} px · ${(d?.probs ?? []).slice(0, 3).map((p) => `${label(p.id)} ${f2(p.p)}`).join('  ')}`,
          `highlighted ${label(out?.focusId)}   committed ${label(s.lastCommit)}`,
          `dwell       ${d?.state ?? '—'} · ${pct(d?.progress ?? 0)} of ${f0(d?.requiredMs)} ms · phase ${d?.phase ?? '—'}`,
          `timing      ${fr?.fps ?? '—'} fps · landmarks ${f2(fr?.inferenceMs)} ms · appearance ${fr?.appearanceMs != null ? `${f2(fr.appearanceMs)} ms` : appearanceStatus} · frame age ${f0(g ? now - g.t : null)} ms · capture→cursor ${f0(d?.latencyMs)} ms`,
          `eyes        L ${eye(f?.left)} · R ${eye(f?.right)}`,
          `head        yaw ${deg(f?.pose.yaw)} pitch ${deg(f?.pose.pitch)} roll ${deg(f?.pose.roll)} · x ${f0(f?.pose.tx)} y ${f0(f?.pose.ty)} z ${f0(f?.pose.tz)} cm`,
          `status      ${g?.status ?? '—'} · blink ${g?.blink ?? '—'} · confidence ${f2(g?.confidence)}`,
        ].join('\n');
      }
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [running, labMode, condition, outputRef, next, finish, appearanceStatus]);

  const rec = useMemo(() => (result && result.trials.length ? recommendKeyboard(result.summary) : null), [result]);

  const exportJson = () => {
    try {
      const url = URL.createObjectURL(new Blob([JSON.stringify(history, null, 1)], { type: 'application/json' }));
      const a = document.createElement('a');
      a.href = url;
      a.download = `eyechat-gazelab-${Date.now()}.json`;
      a.click();
      URL.revokeObjectURL(url);
    } catch {
      /* ignore */
    }
  };

  const s = result?.summary;
  const labelOf = (id: string) => result?.trials.find((t) => t.target.id === id)?.target.label ?? st.current.keys.find((k) => k.id === id)?.label ?? id;
  const eng = calibration?.engines;

  return (
    <>
      <canvas ref={canvasRef} className="gazelab__canvas" aria-hidden="true" />
      <section className="gazelab" role="dialog" aria-label="Gaze Lab" data-running={running || undefined}>
        <header className="gazelab__head">
          <h2>
            <FlaskConical size={18} aria-hidden /> Gaze Lab <span className="gazelab__dry">dry run — nothing is typed</span>
          </h2>
          <div className="gazelab__controls">
            <div className="segmented" role="radiogroup" aria-label="Lab block">
              {(Object.keys(MODE_LABEL) as Mode[]).map((m) => (
                <button key={m} type="button" role="radio" aria-checked={labMode === m} disabled={running} onClick={() => setLabMode(m)}>
                  {MODE_LABEL[m]}
                </button>
              ))}
            </div>
            <button type="button" className="icon-button" onClick={exportJson} aria-label="Export all lab runs (JSON)">
              <Download size={18} />
            </button>
            <button type="button" className="icon-button" onClick={onClose} aria-label="Close Gaze Lab">
              <X size={18} />
            </button>
          </div>
        </header>

        {labMode !== 'watch' && labMode !== 'engines' && (
          <div className="gazelab__controls gazelab__controls--row">
            <div className="segmented" role="radiogroup" aria-label="Condition">
              {(Object.keys(CONDITION_LABEL) as Condition[]).map((c) => (
                <button key={c} type="button" role="radio" aria-checked={condition === c} disabled={running} onClick={() => setCondition(c)}>
                  {CONDITION_LABEL[c]}
                </button>
              ))}
            </div>
            {labMode !== 'phrases' && (
              <label className="gazelab__reps">
                × <input type="number" min={1} max={5} value={reps} disabled={running} onChange={(e) => setReps(Math.min(5, Math.max(1, Number(e.target.value) || 1)))} />
              </label>
            )}
            {labMode === 'letters' && (
              <label className="gazelab__check">
                <input type="checkbox" checked={digits} disabled={running} onChange={(e) => setDigits(e.target.checked)} /> + digits 0–9
              </label>
            )}
            {running ? (
              <button type="button" className="button button--small" onClick={stop}>
                <Square size={14} aria-hidden /> Stop
              </button>
            ) : (
              <button type="button" className="button button--small button--primary" onClick={() => start(labMode)}>
                <Play size={14} aria-hidden /> Start
              </button>
            )}
          </div>
        )}

        {prompt && (
          <div className="gazelab__prompt" aria-live="assertive">
            {prompt.n > 0 ? (
              <>
                Look at <strong>{prompt.label}</strong> <span>{prompt.i}/{prompt.n}</span>
                <small>
                  {prompt.hint ? `${prompt.hint} · ` : ''}
                  {CONDITION_HINT[condition]}
                </small>
              </>
            ) : (
              prompt.label
            )}
          </div>
        )}
        {!prompt && !s && labMode !== 'engines' && (
          <p className="gazelab__note">
            White ring = target · red = raw gaze · blue = filtered gaze · amber = candidate · green = dwell target. Commits are captured, not typed
            {lastCommit ? ` (last: ${lastCommit})` : ''}. Old engines (V4, V3) are replayed on the same gaze for comparison.
          </p>
        )}

        {labMode === 'engines' && (
          <>
            <p className="gazelab__note">
              <strong>Engine A</strong> (MediaPipe landmarks + personal model) vs <strong>engine B</strong> (appearance CNN gaze-estimation-adas-0002, Apache-2.0), measured at the last
              calibration on held-out targets:{' '}
              {eng
                ? `A ${f0(eng.landmarkPx)} px · B ${eng.appearancePx === null ? 'did not run' : `${f0(eng.appearancePx)} px`} → using ${eng.chosen === 'appearance' ? 'B' : 'A'}${eng.chosen === 'appearance' ? ` (pose variant ${eng.appearanceVariant})` : ''}.`
                : 'not available — calibrate first.'}{' '}
              Engine B status: {appearanceStatus}. Engine C (WebGazer, optional) is compared below on held-out keys.
            </p>
            <EngineComparison keys={() => readTargets().filter((k) => k.id.startsWith('kb-char-'))} latestA={() => st.current.lastSample?.raw ?? null} />
          </>
        )}

        <pre ref={panelRef} className="gazelab__data" />

        {s && result && (
          <div className="gazelab__result">
            <p>
              <strong>{s.n}</strong> prompts ({MODE_LABEL[result.mode]}, {CONDITION_LABEL[result.condition]}) · intended key <strong>{pct(s.stage.committed)}</strong> · wrong {s.wrongCommits} (adjacent{' '}
              {pct(s.adjacentRate)} of prompts) · missed {s.missed} · CER {pct(s.cer)} · accidental {result.accidental} · blink-caused {s.blinkErrors} · {s.correctPerMin.toFixed(1)} correct/min
            </p>
            <p>
              Gaze error (raw, per sample): median <strong>{f0(s.medianErrorPx)} px</strong>, 95th percentile <strong>{f0(s.p95ErrorPx)} px</strong> · key {f0(s.keyPx?.w)}×{f0(s.keyPx?.h)} px · calibration{' '}
              {result.calibrationMs ? `${(result.calibrationMs / 1000).toFixed(1)} s` : '—'} · estimation {result.gazeEngine === 'appearance' ? 'engine B' : 'engine A'}
            </p>
            <table className="keytable">
              <thead>
                <tr>
                  <th>On the prompted key</th>
                  <th>Raw gaze</th>
                  <th>Filtered</th>
                  <th>Highlighted</th>
                  <th>Committed (V5)</th>
                  {Object.keys(s.shadow).map((k) => (
                    <th key={k}>{k} (same gaze)</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Accuracy</td>
                  <td>{pct(s.stage.raw)}</td>
                  <td>{pct(s.stage.filtered)}</td>
                  <td>{pct(s.stage.highlighted)}</td>
                  <td>{pct(s.stage.committed)}</td>
                  {Object.entries(s.shadow).map(([k, r]) => (
                    <td key={k}>
                      {pct(r.correct / Math.max(r.n, 1))} · {r.wrong} wrong · {r.missed} missed
                    </td>
                  ))}
                </tr>
              </tbody>
            </table>
            <ul className="sheet__list">
              {(Object.keys(s.failures) as FailureStage[])
                .filter((k) => k !== 'ok' && s.failures[k] > 0)
                .map((k) => (
                  <li key={k}>
                    {STAGE_LABEL[k]}: {s.failures[k]}
                  </li>
                ))}
              <li>
                Axes (raw gaze vs key position): x slope {f2(s.x?.slope)} ({s.x?.verdict ?? '—'}, bias {f0(s.x?.biasPx)} px) · y slope {f2(s.y?.slope)} ({s.y?.verdict ?? '—'}, bias {f0(s.y?.biasPx)} px)
              </li>
              <li>Row bias (dx, dy px): {s.rows.map((r) => `row ${r.row + 1}: ${f0(r.dx)}, ${f0(r.dy)}`).join(' · ')}</li>
            </ul>
            <ConfusionMatrix trials={result.trials} labelOf={labelOf} />
            {rec && (
              <div className="gazelab__rec">
                <span>
                  <strong>{ADVICE_LABEL[rec.mode]}</strong> — {rec.reason}
                </span>
                {(rec.mode === 'larger-keys' || rec.mode === 'recalibrate') && (
                  <button type="button" className="button button--small" onClick={() => onApplyRecommendation(rec.mode)}>
                    {rec.mode === 'larger-keys' ? 'Use larger keys' : 'Recalibrate'}
                  </button>
                )}
              </div>
            )}
          </div>
        )}

        {!running && history.length > 0 && <ConditionTable runs={history.slice(-12)} />}
      </section>
    </>
  );
}

const ADVICE_LABEL: Record<KeyboardAdvice, string> = {
  direct: 'Direct typing meets the goal',
  'measure-more': 'Measure more',
  recalibrate: 'Recalibrate',
  'larger-keys': 'Larger keys',
  'larger-display': 'Larger display needed',
  'selection-bug': 'Selection defect',
};

/** Intended (rows) × committed (columns) counts. Only keys that occurred are shown. */
function ConfusionMatrix({ trials, labelOf }: { trials: LabTrial[]; labelOf: (id: string) => string }) {
  const rows = [...new Set(trials.map((t) => t.target.id))].sort((a, b) => labelOf(a).localeCompare(labelOf(b)));
  const cols = [...new Set(trials.map((t) => t.committed ?? '∅'))].sort((a, b) => (a === '∅' ? 1 : b === '∅' ? -1 : labelOf(a).localeCompare(labelOf(b))));
  if (rows.length > 40) return null;
  const count = (r: string, c: string) => trials.filter((t) => t.target.id === r && (t.committed ?? '∅') === c).length;
  return (
    <details className="gazelab__matrix">
      <summary>Confusion matrix (intended → committed)</summary>
      <table className="keytable keytable--matrix">
        <thead>
          <tr>
            <th />
            {cols.map((c) => (
              <th key={c}>{c === '∅' ? 'none' : labelOf(c)}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r}>
              <th>{labelOf(r)}</th>
              {cols.map((c) => {
                const n = count(r, c);
                return (
                  <td key={c} data-diag={c === r || undefined} data-err={(n > 0 && c !== r) || undefined}>
                    {n || ''}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </details>
  );
}

/** Recent runs side by side: compare conditions (head still / moving / blinking) and blocks. */
function ConditionTable({ runs }: { runs: StoredRun[] }) {
  return (
    <details className="gazelab__matrix">
      <summary>Recent runs by condition (head-motion and blink effects)</summary>
      <table className="keytable">
        <thead>
          <tr>
            <th>When</th>
            <th>Block</th>
            <th>Condition</th>
            <th>Engine</th>
            <th>Intended key</th>
            <th>Wrong</th>
            <th>Missed</th>
            <th>Blink-caused</th>
            <th>p95 error</th>
          </tr>
        </thead>
        <tbody>
          {[...runs].reverse().map((r) => (
            <tr key={r.at}>
              <td>{new Date(r.at).toLocaleTimeString()}</td>
              <td>{MODE_LABEL[r.mode] ?? r.mode}</td>
              <td>{CONDITION_LABEL[r.condition] ?? r.condition}</td>
              <td>
                {r.engine.toUpperCase()} · {r.gazeEngine === 'appearance' ? 'B' : 'A'}
              </td>
              <td>{pct(r.summary.stage.committed)}</td>
              <td>{r.summary.wrongCommits}</td>
              <td>{r.summary.missed}</td>
              <td>{r.summary.blinkErrors ?? '—'}</td>
              <td>{f0(r.summary.p95ErrorPx)} px</td>
            </tr>
          ))}
        </tbody>
      </table>
    </details>
  );
}
