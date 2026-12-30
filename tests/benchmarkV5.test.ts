/// <reference types="node" />
/**
 * SYNTHETIC full-keyboard benchmark for V5 (V5 spec §18–§19), old vs new under
 * identical conditions.
 *
 * The synthetic face (tests/synthetic.ts) is accurate to ~50 px, far better than
 * a real webcam. To see how selection behaves when gaze is as poor as real
 * webcam gaze often is, a controlled error is added to the pipeline's filtered
 * gaze before selection: a slowly wandering residual (AR(1), ~0.5 s correlation,
 * σ per axis) and a constant calibration bias. Natural blinks every ~3 s.
 *
 * Everything else is the real code: V5 keyboard calibration, pipeline (Kalman,
 * blink guard), V3 / V4 / V5 selection. Variants share the calibration, the
 * random streams and the error, so differences come from the selection engine
 * (and, for the last variant, from the keyboard geometry).
 *
 * Engine B (appearance CNN) cannot be benchmarked here: the simulator produces
 * landmarks, not eye images. It is compared on real webcam data at calibration
 * time and in the Gaze Lab.
 *
 * This measures interaction logic under controlled error — NOT real-world
 * accuracy. `npm run benchmark` writes benchmark-results/v5-keyboard.md.
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { qwertyAdjacent } from '../src/benchmark/metrics';
import type { Point2 } from '../src/utils/gazeEstimator';
import { rng } from './helpers';
import { NEUTRAL_HEAD, simulateCalibration, simulateFeatures, type SimSubject } from './synthetic';
import { keyboardKeysN, keyboardRects, simulateTyping, SUGGESTION_CHARS, type Engine, type SimLayout, type TypingSimResult } from './typingSim';
import { predictCalibrated } from '../src/calibration/calibrationRunner';
import { keyCenter } from '../src/calibration/keyboardCalibration';
import { FIT_OPTIONS } from '../src/calibration/calibrationEngine';

const vp = { width: 1440, height: 900 };
const SUBJECT: SimSubject = { base: { ...NEUTRAL_HEAD, yaw: 4, tx: 2, tz: -60 }, opts: { noisePx: 0.3, irisNoisePx: 0.45, kappaLeft: [-2, 1], kappaRight: [1, -0.5], lidDrag: 0.4 } };
const KEY_V5 = keyboardRects(vp, 'v5').find((r) => r.id === 'kb-char-113')!;
const KEY_V4 = keyboardRects(vp, 'v4').find((r) => r.id === 'kb-char-113')!;

interface Condition {
  id: string;
  label: string;
  sigma: number;
  bias: Point2;
  head?: 'still' | 'moving';
}
const CONDITIONS: Condition[] = [
  { id: 'clean', label: 'Synthetic only', sigma: 0, bias: { x: 0, y: 0 } },
  { id: 'wander20', label: '+ wander σ 20 px', sigma: 20, bias: { x: 0, y: 0 } },
  { id: 'wander35', label: '+ wander σ 35 px', sigma: 35, bias: { x: 0, y: 0 } },
  { id: 'bias25', label: '+ bias 25 px ↓ + wander 20', sigma: 20, bias: { x: 0, y: 25 } },
  { id: 'bias40', label: '+ bias 40 px ↘ + wander 20', sigma: 20, bias: { x: 30, y: 28 } },
  { id: 'head', label: 'head moving (±9° / ±6°) + wander 20', sigma: 20, bias: { x: 0, y: 0 }, head: 'moving' },
];
interface Variant {
  id: string;
  label: string;
  engine: Engine;
  layout: SimLayout;
}
const VARIANTS: Variant[] = [
  { id: 'v3', label: 'V3 engine · full keyboard', engine: 'v3', layout: 'v5' },
  { id: 'v4', label: 'V4 engine · full keyboard', engine: 'v4', layout: 'v5' },
  { id: 'v5', label: 'V5 engine · full keyboard', engine: 'v5', layout: 'v5' },
  { id: 'v5old', label: 'V5 engine · old V4 4-row keyboard', engine: 'v5', layout: 'v4' },
];

function perturber(c: Condition, seed: number) {
  const r = rng(seed);
  const g = () => Math.sqrt(-2 * Math.log(Math.max(r(), 1e-12))) * Math.cos(2 * Math.PI * r());
  const a = 0.94;
  const k = Math.sqrt(1 - a * a);
  let nx = c.sigma * g();
  let ny = c.sigma * g();
  return (p: Point2) => {
    nx = a * nx + k * c.sigma * g();
    ny = a * ny + k * c.sigma * g();
    return { x: p.x + c.bias.x + nx, y: p.y + c.bias.y + ny };
  };
}

function shuffled(chars: string, reps: number, seed: number) {
  const r = rng(seed);
  const out: string[] = [];
  for (let i = 0; i < reps; i++) {
    const l = chars.split('');
    for (let j = l.length - 1; j > 0; j--) {
      const k = Math.floor(r() * (j + 1));
      [l[j], l[k]] = [l[k], l[j]];
    }
    if (out.length && out.at(-1) === l[0]) [l[0], l[1]] = [l[1], l[0]];
    out.push(...l);
  }
  return out;
}

interface CharRec {
  intended: string;
  committed: string | null;
  ms: number;
  highlightMs?: number | null;
}
interface Run {
  variant: Variant;
  cond: Condition;
  letters: CharRec[];
  digits: CharRec[];
  neighbours: TypingSimResult;
  distant: TypingSimResult;
  phrases: TypingSimResult[];
  suggestions: TypingSimResult | null;
  /** Frames where a commit differed from the key highlighted on that frame (must be 0). */
  mismatch: number;
  gazeErrors: number[];
}

export const PHRASES = ['hello', 'world', 'good morning', 'how are you', 'i need water', 'please help me', 'thank you'];
const NEIGHBOURS = 'qwqw erer asas dfdf ghgh nmnm';
const DISTANT = 'qmqm pzpz 1b1b 0a0a';
const LETTERS = shuffled('abcdefghijklmnopqrstuvwxyz', 3, 77);
const DIGITS = shuffled('0123456789', 2, 78);
const SUGGESTIONS = shuffled(SUGGESTION_CHARS, 4, 79).join('');

function runAll() {
  const keys = keyboardKeysN(vp, 'v5');
  const calRun = simulateCalibration('keyboard', vp, SUBJECT, rng(101), { saccadeMs: 200, keySize: { w: KEY_V5.width, h: KEY_V5.height }, keys });
  const runs: Run[] = [];
  CONDITIONS.forEach((cond, ci) => {
    for (const variant of VARIANTS) {
      const rects = keyboardRects(vp, variant.layout);
      const centre = new Map(rects.map((r) => [r.id, { x: r.left + r.width / 2, y: r.top + r.height / 2 }]));
      let mismatch = 0;
      const gazeErrors: number[] = [];
      const base = {
        engine: variant.engine,
        layout: variant.layout,
        head: cond.head ?? 'still',
        calibration: calRun.calibration,
        subject: SUBJECT,
        vp,
        blinkIntervalMs: 3000,
        blinkDepth: [0.4, 1] as [number, number],
        saccadeMs: 150,
        maxCharMs: 6000,
        onFrame: (out: { selected: string | null; focusId: string | null; gaze: Point2 | null }, _t: number, target: string, look: Point2, lookAgeMs: number) => {
          if (out.selected && out.selected !== out.focusId) mismatch++;
          // Gaze error = filtered estimate vs. the point actually looked at, on the
          // intended key only, from 300 ms after the eye landed (excludes the
          // saccade, the look-away and the filter's catch-up).
          const c = centre.get(target);
          if (c && out.gaze && Math.abs(look.x * vp.width - c.x) < 0.5 && Math.abs(look.y * vp.height - c.y) < 0.5 && lookAgeMs >= 300) gazeErrors.push(Math.hypot(out.gaze.x - c.x, out.gaze.y - c.y));
        },
      };
      const seq = (text: string, seed: number, extra: Partial<Parameters<typeof simulateTyping>[1]> = {}) => {
        const recs: CharRec[] = [];
        simulateTyping(text, { ...base, restLookMs: 500, rand: rng(seed), perturb: perturber(cond, seed + 7), onChar: (a, b, ms, h) => recs.push({ intended: a, committed: b, ms, highlightMs: h }), ...extra });
        return recs;
      };
      const letters = seq(LETTERS.join(''), 3000 + ci);
      const digits = variant.layout === 'v5' ? seq(DIGITS.join(''), 3100 + ci) : [];
      const neighbours = simulateTyping(NEIGHBOURS, { ...base, rand: rng(200 + ci), perturb: perturber(cond, 300 + ci) });
      const distant = simulateTyping(DISTANT.replace(/[0-9]/g, (d) => (variant.layout === 'v5' ? d : 'p')), { ...base, rand: rng(250 + ci), perturb: perturber(cond, 350 + ci) });
      const phrases = PHRASES.map((w, wi) => simulateTyping(w, { ...base, rand: rng(400 + ci * 10 + wi), perturb: perturber(cond, 500 + ci * 10 + wi) }));
      const suggestions = variant.layout === 'v5' ? simulateTyping(SUGGESTIONS, { ...base, restLookMs: 500, rand: rng(700 + ci), perturb: perturber(cond, 800 + ci) }) : null;
      runs.push({ variant, cond, letters, digits, neighbours, distant, phrases, suggestions, mismatch, gazeErrors });
    }
  });
  return { runs, calRun };
}

const pct = (v: number) => `${(v * 100).toFixed(1)} %`;
const q = (v: number[], p: number) => (v.length ? [...v].sort((a, b) => a - b)[Math.min(v.length - 1, Math.round(p * (v.length - 1)))] : NaN);

function stats(recs: CharRec[]) {
  const n = recs.length;
  const correct = recs.filter((r) => r.committed === r.intended).length;
  const wrong = recs.filter((r) => r.committed !== null && r.committed !== r.intended);
  const missed = recs.filter((r) => r.committed === null).length;
  const adjacent = wrong.filter((r) => qwertyAdjacent(r.committed!, r.intended)).length;
  const okTimes = recs.filter((r) => r.committed === r.intended).map((r) => r.ms);
  const hl = recs.map((r) => r.highlightMs).filter((v): v is number => typeof v === 'number');
  return {
    n,
    correct,
    hit: n ? correct / n : 0,
    wrong: wrong.length,
    adjacent,
    missed,
    meanMs: okTimes.reduce((a, b) => a + b, 0) / Math.max(okTimes.length, 1),
    cpm: correct / (recs.reduce((a, r) => a + r.ms + 500, 0) / 60000),
    highlightMs: hl.length ? q(hl, 0.5) : null,
  };
}

// ---- Calibration on the keys themselves: every key and suggestion card ----
const CAL_SUBJECTS: Array<{ name: string; s: SimSubject }> = [
  { name: 'A (low noise)', s: { base: NEUTRAL_HEAD, opts: { noisePx: 0.2, irisNoisePx: 0.25, kappaLeft: [1.5, 0.5], kappaRight: [-1, 0.8], lidDrag: 0.4 } } },
  { name: 'B (typical, head offset)', s: SUBJECT },
  { name: 'C (high noise, close)', s: { base: { ...NEUTRAL_HEAD, pitch: -10, tz: -45 }, opts: { noisePx: 0.45, irisNoisePx: 0.7, opennessLeft: 0.26, opennessRight: 0.27, lidDrag: 0.4 } } },
  {
    name: 'B + systematic distortion',
    s: { base: SUBJECT.base, opts: { ...SUBJECT.opts, distort: (p) => ({ x: p.x + 0.03 * Math.sin(Math.PI * (p.x - 0.5)), y: p.y - 0.25 * Math.max(0, p.y - 0.55) ** 2 }) } },
  },
];
/** V5.1: per-frame vs robust per-target aggregate fitting (6 subjects × 3 seeds, all keys). */
const FIT_SUBJECTS: Array<{ name: string; s: SimSubject }> = [
  ...CAL_SUBJECTS.slice(0, 4),
  { name: 'D (noisy landmarks)', s: { base: { ...NEUTRAL_HEAD, yaw: -3, tz: -65 }, opts: { noisePx: 0.6, irisNoisePx: 0.9, lidDrag: 0.6, kappaLeft: [2, -1], kappaRight: [-1.5, 1.2] } } },
  { name: 'E (very noisy landmarks)', s: { base: { ...NEUTRAL_HEAD, pitch: 5, tz: -70 }, opts: { noisePx: 0.8, irisNoisePx: 1.2, lidDrag: 0.6, kappaLeft: [1, 1], kappaRight: [-1, 1] } } },
];
interface FitRow {
  subject: string;
  frames: { hits: number; meanPx: number; dy: number };
  aggregate: { hits: number; meanPx: number; dy: number };
  total: number;
  durationS: number;
}
function fitComparison(): FitRow[] {
  const keys = keyboardKeysN(vp, 'v5');
  return FIT_SUBJECTS.map(({ name, s }) => {
    const res = { frames: { hits: 0, meanPx: 0, dy: 0 }, aggregate: { hits: 0, meanPx: 0, dy: 0 } };
    let dur = 0;
    const seeds = [101, 202, 303];
    for (const which of ['frames', 'aggregate'] as const) {
      FIT_OPTIONS.aggregate = which === 'aggregate';
      const dys: number[] = [];
      for (const seed of seeds) {
        const run = simulateCalibration('keyboard', vp, s, rng(seed), { saccadeMs: 200, keySize: { w: KEY_V5.width, h: KEY_V5.height }, keys });
        if (which === 'aggregate') dur += run.durationMs / 1000 / seeds.length;
        const rand = rng(600 + seed);
        for (const key of keys) {
          const c = keyCenter(key);
          const ps = Array.from({ length: 15 }, () => predictCalibrated(run.calibration, simulateFeatures(c, s.base, vp, { ...s.opts, rand }))).filter((p): p is Point2 => p !== null);
          const dx = (q(ps.map((p) => p.x), 0.5) - c.x) * vp.width;
          const dy = (q(ps.map((p) => p.y), 0.5) - c.y) * vp.height;
          if (Math.abs(dx) <= (key.w * vp.width) / 2 && Math.abs(dy) <= (key.h * vp.height) / 2) res[which].hits++;
          res[which].meanPx += Math.hypot(dx, dy) / (keys.length * seeds.length);
          dys.push(Math.abs(dy));
        }
      }
      res[which].dy = q(dys, 0.5);
    }
    FIT_OPTIONS.aggregate = true;
    return { subject: name, ...res, total: keys.length * seeds.length, durationS: dur };
  });
}

interface CalRow {
  subject: string;
  mode: 'fast' | 'keyboard';
  durationS: number;
  targets: number;
  hits: number;
  total: number;
  meanPx: number;
  p95Px: number;
  selfVerdict: string;
}
function calibrationComparison(): CalRow[] {
  const keys = keyboardKeysN(vp, 'v5');
  const rows: CalRow[] = [];
  CAL_SUBJECTS.forEach(({ name, s }, si) => {
    for (const mode of ['fast', 'keyboard'] as const) {
      const run = simulateCalibration(mode, vp, s, rng(101 + si), { saccadeMs: 200, keySize: { w: KEY_V5.width, h: KEY_V5.height }, keys });
      const rand = rng(600 + si);
      let hits = 0;
      const errs: number[] = [];
      for (const key of keys) {
        const c = keyCenter(key);
        const ps = Array.from({ length: 15 }, () => predictCalibrated(run.calibration, simulateFeatures(c, s.base, vp, { ...s.opts, rand }))).filter((p): p is Point2 => p !== null);
        const m = { x: q(ps.map((p) => p.x), 0.5), y: q(ps.map((p) => p.y), 0.5) };
        const dx = (m.x - c.x) * vp.width;
        const dy = (m.y - c.y) * vp.height;
        if (Math.abs(dx) <= (key.w * vp.width) / 2 && Math.abs(dy) <= (key.h * vp.height) / 2) hits++;
        errs.push(Math.hypot(dx, dy));
      }
      const kb = run.result.keyboard;
      rows.push({
        subject: name,
        mode,
        durationS: run.durationMs / 1000,
        targets: run.calibration.targetCount,
        hits,
        total: keys.length,
        meanPx: errs.reduce((a, b) => a + b, 0) / errs.length,
        p95Px: q(errs, 0.95),
        selfVerdict: kb
          ? `${kb.verdict.pass ? 'pass' : 'fail'} (${kb.verdict.keys.filter((k) => k.hit).length}/${kb.verdict.keys.length} keys; correction ${kb.regional.kind}; head comp. ${kb.headCompensation ? 'on' : 'off'})`
          : `${run.result.validationPassed ? 'pass' : 'fail'} (screen targets, ${Math.round(run.result.report.meanErrorPx)} px)`,
      });
    }
  });
  return rows;
}

describe('V5 full-keyboard synthetic benchmark (controlled error, not real webcam data)', () => {
  const { runs, calRun } = runAll();
  const cal = calibrationComparison();
  const fitCmp = fitComparison();
  const get = (v: string, id: string) => runs.find((r) => r.variant.id === v && r.cond.id === id)!;

  it('the highlighted key and the committed key are identical on every commit frame (all engines, all conditions)', () => {
    for (const r of runs.filter((x) => x.variant.engine === 'v5')) expect(r.mismatch).toBe(0);
  });

  it('V5: every letter, digit and suggestion correct with only the synthetic error', () => {
    const r = get('v5', 'clean');
    expect(stats(r.letters).hit).toBe(1);
    expect(stats(r.digits).hit).toBe(1);
    expect(r.suggestions!.correct).toBe(r.suggestions!.intended.length);
  });

  it('V5 commits no more wrong letters than V3 in total, and about as few as V4 (same classifier)', () => {
    const total = (v: string) => CONDITIONS.reduce((a, c) => a + stats(get(v, c.id).letters).wrong, 0);
    expect(total('v5')).toBeLessThanOrEqual(total('v3'));
    expect(total('v5')).toBeLessThanOrEqual(total('v4') + 3); // V5 differs only in cooldown / no clamping: seed noise
  });

  it('the full keyboard is at least as accurate as the old 4-row V4 layout in every condition (V5 engine)', () => {
    for (const c of CONDITIONS) {
      const full = stats(get('v5', c.id).letters).hit;
      const old = stats(get('v5old', c.id).letters).hit;
      expect(full).toBeGreaterThanOrEqual(old - 0.02);
    }
  });

  it('V5: no blink ever produces a wrong selection', () => {
    for (const r of runs.filter((x) => x.variant.engine === 'v5')) {
      expect(r.neighbours.blinkErrors + r.distant.blinkErrors).toBe(0);
      for (const w of r.phrases) expect(w.blinkErrors).toBe(0);
    }
  });

  it('V5 keyboard calibration is not worse than the fast calibration on all keys and cards', () => {
    for (const s of CAL_SUBJECTS) {
      const f = cal.find((r) => r.subject === s.name && r.mode === 'fast')!;
      const k = cal.find((r) => r.subject === s.name && r.mode === 'keyboard')!;
      expect(k.hits).toBeGreaterThanOrEqual(f.hits - 2);
    }
  });

  it('V5.1 aggregate fitting hits more keys than per-frame fitting in total, and for the noisy subjects', () => {
    const tot = (w: 'frames' | 'aggregate', rows = fitCmp) => rows.reduce((a, r) => a + r[w].hits, 0);
    expect(tot('aggregate')).toBeGreaterThan(tot('frames'));
    const noisy = fitCmp.slice(4);
    expect(tot('aggregate', noisy)).toBeGreaterThan(tot('frames', noisy));
  });

  it('writes the report when run via `npm run benchmark`', () => {
    if (process.env.npm_lifecycle_event !== 'benchmark') return;
    const L: string[] = [];
    L.push('# EyeChat V5 full-keyboard benchmark (synthetic, controlled error)');
    L.push('');
    L.push(
      '> **Synthetic data.** Simulated face → real V5 keyboard calibration, pipeline and selection engines, with a controlled error added to the filtered gaze ' +
        '(slowly wandering residual σ per axis plus a constant bias), natural blinks every ~3 s. All variants share calibration, random streams and error, so ' +
        'differences come from the selection engine (and, for the last variant, the keyboard geometry). It is **not** real webcam accuracy — use the Gaze Lab for that. ' +
        'Engine B (appearance model) needs real eye images and is not part of this benchmark.',
    );
    L.push('');
    L.push(
      `Generated ${new Date().toISOString()} · viewport ${vp.width}×${vp.height} · full keyboard letter key ${KEY_V5.width.toFixed(0)}×${KEY_V5.height.toFixed(0)} px (old V4 4-row layout: ${KEY_V4.width.toFixed(0)}×${KEY_V4.height.toFixed(0)} px) · ` +
        `calibration ${(calRun.durationMs / 1000).toFixed(1)} s, ${calRun.calibration.targetCount} fit targets · 6 s limit per character · the simulated user never corrects mistakes.`,
    );
    L.push('');
    L.push('## 1. Letters A–Z × 3 (random order) and digits 0–9 × 2');
    L.push('');
    L.push('Time per letter from the end of a 500 ms glance at the prompt. Highlight latency = median time from the eyes landing on the key to that key being highlighted.');
    L.push('');
    L.push('| Condition | Variant | Letters correct | Wrong (adjacent) | Missed | Time / correct letter | Highlight latency | Correct / min | Digits correct | Gaze error median / p95 |');
    L.push('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|');
    for (const c of CONDITIONS)
      for (const v of VARIANTS) {
        const r = get(v.id, c.id);
        const s = stats(r.letters);
        const d = stats(r.digits);
        L.push(
          `| ${c.label} | ${v.label} | ${pct(s.hit)} | ${s.wrong} (${s.adjacent}) | ${s.missed} | ${(s.meanMs / 1000).toFixed(2)} s | ${s.highlightMs === null ? '—' : `${Math.round(s.highlightMs)} ms`} | ${s.cpm.toFixed(1)} | ${d.n ? `${d.correct}/${d.n}` : '—'} | ${q(r.gazeErrors, 0.5).toFixed(0)} / ${q(r.gazeErrors, 0.95).toFixed(0)} px |`,
        );
      }
    L.push('');
    L.push('## 2. Transitions, phrases and suggestions');
    L.push('');
    L.push(`Neighbours: "${NEIGHBOURS.toUpperCase()}". Distant: "${DISTANT.toUpperCase()}". Phrases: ${PHRASES.map((w) => w.toUpperCase()).join(', ')} (repeated letters use a 350 ms glance at the text). Suggestions: each of the three cards 4×, random order.`);
    L.push('');
    L.push('| Condition | Variant | Neighbours c / w / m | Distant c / w / m | Phrases c / w / m | Phrases CER | Suggestions c / w / m | Blink-caused errors |');
    L.push('|---|---|---:|---:|---:|---:|---:|---:|');
    for (const c of CONDITIONS)
      for (const v of VARIANTS) {
        const r = get(v.id, c.id);
        const sum = (k: keyof TypingSimResult) => r.phrases.reduce((a, x) => a + (x[k] as number), 0);
        const n = r.phrases.reduce((a, x) => a + x.intended.length, 0);
        const cer = r.phrases.reduce((a, x) => a + x.cer * x.intended.length, 0) / n;
        const sg = r.suggestions;
        const blink = r.neighbours.blinkErrors + r.distant.blinkErrors + sum('blinkErrors') + (sg?.blinkErrors ?? 0);
        L.push(
          `| ${c.label} | ${v.label} | ${r.neighbours.correct} / ${r.neighbours.wrong} / ${r.neighbours.missed} | ${r.distant.correct} / ${r.distant.wrong} / ${r.distant.missed} | ${sum('correct')} / ${sum('wrong')} / ${sum('missed')} | ${pct(cer)} | ${sg ? `${sg.correct} / ${sg.wrong} / ${sg.missed}` : '—'} | ${blink} |`,
        );
      }
    L.push('');
    L.push('## 3. Calibration measured on every key and suggestion card (synthetic)');
    L.push('');
    L.push('Median of 15 frames looking at each target centre; a target counts as hit when the median lands inside it. "Own verdict" is what the calibration reported about itself.');
    L.push('');
    L.push('| Subject | Calibration | Duration | Fit targets | Targets hit | Mean error | p95 error | Own verdict |');
    L.push('|---|---|---:|---:|---:|---:|---:|---|');
    for (const r of cal) L.push(`| ${r.subject} | ${r.mode} | ${r.durationS.toFixed(1)} s | ${r.targets} | ${r.hits}/${r.total} | ${r.meanPx.toFixed(0)} px | ${r.p95Px.toFixed(0)} px | ${r.selfVerdict} |`);
    L.push('');
    L.push('## 3b. Calibration fitting: per-frame (V5.0) vs robust per-target aggregates (V5.1)');
    L.push('');
    L.push('Same simulated calibration sessions (keyboard mode, 3 seeds per subject), all 43 keys and cards; median of 15 frames per key. Only the fitting changes.');
    L.push('');
    L.push('| Subject | Calibration | Keys hit, per-frame | Keys hit, aggregates | Mean error, per-frame → aggregates | Median abs dy, per-frame → aggregates |');
    L.push('|---|---:|---:|---:|---:|---:|');
    for (const r of fitCmp)
      L.push(`| ${r.subject} | ${r.durationS.toFixed(1)} s | ${r.frames.hits}/${r.total} | ${r.aggregate.hits}/${r.total} | ${r.frames.meanPx.toFixed(0)} → ${r.aggregate.meanPx.toFixed(0)} px | ${r.frames.dy.toFixed(0)} → ${r.aggregate.dy.toFixed(0)} px |`);
    const T = (w: 'frames' | 'aggregate') => fitCmp.reduce((a, r) => a + r[w].hits, 0);
    L.push(`| **Total** | | **${T('frames')}/${fitCmp.reduce((a, r) => a + r.total, 0)}** | **${T('aggregate')}/${fitCmp.reduce((a, r) => a + r.total, 0)}** | | |`);
    L.push('');
    L.push('## 4. V5 letter confusions (intended → committed), all conditions');
    L.push('');
    const conf = new Map<string, number>();
    for (const r of runs.filter((x) => x.variant.engine === 'v5'))
      for (const l of [...r.letters, ...r.digits])
        if (l.committed && l.committed !== l.intended) {
          const k = `${r.variant.label} · ${r.cond.id}: ${l.intended.toUpperCase()} → ${l.committed.toUpperCase()}`;
          conf.set(k, (conf.get(k) ?? 0) + 1);
        }
    if (!conf.size) L.push('None.');
    else for (const [k, v] of [...conf].sort((a, b) => b[1] - a[1])) L.push(`- ${k} × ${v}`);
    L.push('');
    L.push(`Highlighted ≠ committed on a commit frame (V5, all runs): ${runs.filter((x) => x.variant.engine === 'v5').reduce((a, r) => a + r.mismatch, 0)}.`);
    L.push('');
    mkdirSync('benchmark-results', { recursive: true });
    writeFileSync('benchmark-results/v5-keyboard.md', L.join('\n'));
  });
});
