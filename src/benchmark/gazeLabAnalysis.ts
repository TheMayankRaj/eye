/**
 * Gaze Lab analysis (V4 spec §1–§2, §15): for each prompted key, which stage of
 * the pipeline first went wrong?
 *
 *   raw        median unfiltered gaze → key under it        (estimation + mapping)
 *   filtered   median filtered gaze → key under it          (temporal filtering)
 *   highlighted most frequent highlighted key                (target classifier)
 *   committed  the key the dwell machine committed          (dwell / commit)
 *
 * Plus an axis check over all trials: least-squares slope of estimated vs true
 * key position per axis. A negative slope means an inverted (e.g. mirrored)
 * axis, a slope far below 1 a compressed one, and the intercept a constant bias.
 * Pure functions — the UI records trials from the real webcam.
 */
import type { Point2 } from '../utils/gazeEstimator';

export interface LabKey {
  id: string;
  label: string;
  left: number;
  top: number;
  width: number;
  height: number;
}

export interface LabTrial {
  /** Prompted key. */
  target: LabKey;
  /** Median raw / filtered gaze over the final fixation (CSS px). */
  raw: Point2 | null;
  filtered: Point2 | null;
  /** Key ids by stage (null = none). */
  rawKey: string | null;
  filteredKey: string | null;
  highlighted: string | null;
  committed: string | null;
  /** Time from prompt to commit (or timeout), ms. */
  ms: number;
  /** Blinks seen during the trial. */
  blinks: number;
  /** V5: per-sample raw-gaze errors (px) to the target centre over the final fixation window. */
  errorsPx?: number[];
  /** V5: a blink happened during the dwell that led to the commit. */
  blinkDuringDwell?: boolean;
  /** V5: what the OLD selection engines committed on the same gaze stream (shadow run). */
  shadow?: Record<string, string | null>;
  /** V5: test block ('letters', 'digits', 'neighbours', 'distant', 'phrase', 'suggestions'). */
  block?: string;
}

export type FailureStage = 'ok' | 'estimation' | 'filtering' | 'selection' | 'dwell' | 'no-commit';

export const STAGE_LABEL: Record<FailureStage, string> = {
  ok: 'Correct',
  estimation: 'Gaze estimate on another key (estimation / calibration / mapping)',
  filtering: 'Filtering moved the gaze off the key',
  selection: 'Classifier highlighted another key',
  dwell: 'Dwell committed another key',
  'no-commit': 'Nothing committed (classifier waited — low evidence)',
};

export function keyAt(keys: LabKey[], p: Point2 | null): string | null {
  if (!p) return null;
  return keys.find((k) => p.x >= k.left && p.x <= k.left + k.width && p.y >= k.top && p.y <= k.top + k.height)?.id ?? null;
}

export function failureStage(t: LabTrial): FailureStage {
  const id = t.target.id;
  if (t.committed === id) return 'ok';
  if (t.rawKey !== id) return 'estimation';
  if (t.filteredKey !== id) return 'filtering';
  if (t.highlighted !== id) return 'selection';
  if (t.committed === null) return 'no-commit';
  return 'dwell';
}

function fitLine(xs: number[], ys: number[]): { slope: number; intercept: number; r2: number } | null {
  const n = xs.length;
  if (n < 3) return null;
  const mx = xs.reduce((a, b) => a + b, 0) / n;
  const my = ys.reduce((a, b) => a + b, 0) / n;
  let sxx = 0;
  let sxy = 0;
  let syy = 0;
  for (let i = 0; i < n; i++) {
    sxx += (xs[i] - mx) ** 2;
    sxy += (xs[i] - mx) * (ys[i] - my);
    syy += (ys[i] - my) ** 2;
  }
  if (sxx < 1e-9) return null;
  const slope = sxy / sxx;
  return { slope, intercept: my - slope * mx, r2: syy > 0 ? (sxy * sxy) / (sxx * syy) : 0 };
}

export interface AxisCheck {
  slope: number;
  /** Mean signed error (px) — constant bias. */
  biasPx: number;
  r2: number;
  verdict: 'ok' | 'inverted' | 'compressed' | 'expanded' | 'unreliable';
}

function axisVerdict(slope: number, r2: number): AxisCheck['verdict'] {
  if (r2 < 0.3) return 'unreliable';
  if (slope < 0) return 'inverted';
  if (slope < 0.75) return 'compressed';
  if (slope > 1.33) return 'expanded';
  return 'ok';
}

export interface LabSummary {
  n: number;
  /** Accuracy at each stage: fraction of trials where that stage was on the prompted key. */
  stage: { raw: number; filtered: number; highlighted: number; committed: number };
  failures: Record<FailureStage, number>;
  /** Wrong commits (not missing ones) and how many hit a neighbouring key. */
  wrongCommits: number;
  neighbourErrors: number;
  missed: number;
  /** Mean raw-gaze error and per-axis checks (on the raw stage). */
  meanErrorPx: number | null;
  x: AxisCheck | null;
  y: AxisCheck | null;
  /** Mean dx/dy per keyboard row (top → bottom). */
  rows: Array<{ row: number; n: number; dx: number; dy: number }>;
  confusions: Array<{ intended: string; committed: string; count: number }>;
  meanMs: number;
  /** Error ÷ half key size, a dimensionless margin indicator (≥ 1 means the error exceeds the key). */
  errorToHalfKey: number | null;
  /** V5: median and 95th percentile of the per-sample raw gaze error (px). */
  medianErrorPx: number | null;
  p95ErrorPx: number | null;
  /** V5: median key size of the tested keys (px). */
  keyPx: { w: number; h: number } | null;
  /** V5: character error rate of the committed sequence vs the prompted one (Levenshtein). */
  cer: number;
  /** V5: wrong commits that followed a blink during the dwell. */
  blinkErrors: number;
  /** V5: wrong commits to a key adjacent to the intended one, as a fraction of prompts. */
  adjacentRate: number;
  /** V5: correct characters per minute (prompt time only). */
  correctPerMin: number;
  /** V5: accuracy of the old selection engines replayed on the same gaze (shadow), by engine. */
  shadow: Record<string, { correct: number; wrong: number; missed: number; n: number }>;
}

const centre = (k: LabKey): Point2 => ({ x: k.left + k.width / 2, y: k.top + k.height / 2 });

export function percentileOf(v: number[], q: number): number | null {
  if (!v.length) return null;
  const s = [...v].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.max(0, Math.round(q * (s.length - 1))))];
}

export function levenshtein(a: string[], b: string[]): number {
  const d = Array.from({ length: a.length + 1 }, (_, i) => [i, ...Array<number>(b.length).fill(0)]);
  for (let j = 1; j <= b.length; j++) d[0][j] = j;
  for (let i = 1; i <= a.length; i++)
    for (let j = 1; j <= b.length; j++) d[i][j] = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
  return d[a.length][b.length];
}

export function summarise(trials: LabTrial[], keys: LabKey[]): LabSummary {
  const n = trials.length;
  const frac = (f: (t: LabTrial) => boolean) => (n ? trials.filter(f).length / n : 0);
  const failures: Record<FailureStage, number> = { ok: 0, estimation: 0, filtering: 0, selection: 0, dwell: 0, 'no-commit': 0 };
  for (const t of trials) failures[failureStage(t)]++;

  const neighbours = (a: LabKey, bId: string) => {
    const b = keys.find((k) => k.id === bId);
    if (!b) return false;
    const ca = centre(a);
    const cb = centre(b);
    return Math.abs(ca.x - cb.x) <= Math.max(a.width, b.width) * 1.6 && Math.abs(ca.y - cb.y) <= Math.max(a.height, b.height) * 1.6;
  };
  const wrong = trials.filter((t) => t.committed !== null && t.committed !== t.target.id);

  const withRaw = trials.filter((t) => t.raw);
  const tx = withRaw.map((t) => centre(t.target).x);
  const ty = withRaw.map((t) => centre(t.target).y);
  const ex = withRaw.map((t) => t.raw!.x);
  const ey = withRaw.map((t) => t.raw!.y);
  const lx = fitLine(tx, ex);
  const ly = fitLine(ty, ey);
  const mean = (v: number[]) => (v.length ? v.reduce((a, b) => a + b, 0) / v.length : 0);

  // Rows by key centre y.
  const rowYs = [...new Set(keys.map((k) => Math.round(centre(k).y)))].sort((a, b) => a - b);
  const rowOf = (k: LabKey) => {
    const y = centre(k).y;
    let best = 0;
    rowYs.forEach((ry, i) => {
      if (Math.abs(ry - y) < Math.abs(rowYs[best] - y)) best = i;
    });
    return best;
  };
  const rows = rowYs
    .map((_, row) => {
      const rs = withRaw.filter((t) => rowOf(t.target) === row);
      return { row, n: rs.length, dx: mean(rs.map((t) => t.raw!.x - centre(t.target).x)), dy: mean(rs.map((t) => t.raw!.y - centre(t.target).y)) };
    })
    .filter((r) => r.n > 0);

  const conf = new Map<string, number>();
  const label = (id: string) => keys.find((k) => k.id === id)?.label ?? id;
  for (const t of wrong) {
    const k = `${t.target.label}→${label(t.committed!)}`;
    conf.set(k, (conf.get(k) ?? 0) + 1);
  }
  const errs = withRaw.map((t) => Math.hypot(t.raw!.x - centre(t.target).x, t.raw!.y - centre(t.target).y));
  const halfKey = mean(keys.map((k) => Math.min(k.width, k.height) / 2));

  const sampleErrs = trials.flatMap((t) => t.errorsPx ?? []);
  const pooled = sampleErrs.length ? sampleErrs : errs;
  const tested = [...new Map(trials.map((t) => [t.target.id, t.target])).values()];
  const keyPx = tested.length ? { w: percentileOf(tested.map((k) => k.width), 0.5)!, h: percentileOf(tested.map((k) => k.height), 0.5)! } : null;
  const intended = trials.map((t) => t.target.id);
  const typed = trials.filter((t) => t.committed !== null).map((t) => t.committed!);
  const shadow: LabSummary['shadow'] = {};
  for (const t of trials)
    for (const [eng, id] of Object.entries(t.shadow ?? {})) {
      const r = (shadow[eng] ??= { correct: 0, wrong: 0, missed: 0, n: 0 });
      r.n++;
      if (id === null) r.missed++;
      else if (id === t.target.id) r.correct++;
      else r.wrong++;
    }
  const totalMs = trials.reduce((a, t) => a + t.ms, 0);
  const correct = trials.filter((t) => t.committed === t.target.id).length;

  return {
    n,
    medianErrorPx: percentileOf(pooled, 0.5),
    p95ErrorPx: percentileOf(pooled, 0.95),
    keyPx,
    cer: n ? levenshtein(intended, typed) / n : 0,
    blinkErrors: wrong.filter((t) => t.blinkDuringDwell).length,
    adjacentRate: n ? wrong.filter((t) => neighbours(t.target, t.committed!)).length / n : 0,
    correctPerMin: totalMs > 0 ? correct / (totalMs / 60000) : 0,
    shadow,
    stage: {
      raw: frac((t) => t.rawKey === t.target.id),
      filtered: frac((t) => t.filteredKey === t.target.id),
      highlighted: frac((t) => t.highlighted === t.target.id),
      committed: frac((t) => t.committed === t.target.id),
    },
    failures,
    wrongCommits: wrong.length,
    neighbourErrors: wrong.filter((t) => neighbours(t.target, t.committed!)).length,
    missed: trials.filter((t) => t.committed === null).length,
    meanErrorPx: errs.length ? mean(errs) : null,
    x: lx ? { slope: lx.slope, biasPx: mean(ex.map((v, i) => v - tx[i])), r2: lx.r2, verdict: axisVerdict(lx.slope, lx.r2) } : null,
    y: ly ? { slope: ly.slope, biasPx: mean(ey.map((v, i) => v - ty[i])), r2: ly.r2, verdict: axisVerdict(ly.slope, ly.r2) } : null,
    rows,
    confusions: [...conf].map(([k, count]) => ({ intended: k.split('→')[0], committed: k.split('→')[1], count })).sort((a, b) => b.count - a.count),
    meanMs: mean(trials.map((t) => t.ms)),
    errorToHalfKey: errs.length && halfKey > 0 ? mean(errs) / halfKey : null,
  };
}

export type KeyboardAdvice = 'direct' | 'measure-more' | 'recalibrate' | 'larger-keys' | 'larger-display' | 'selection-bug';

/**
 * What to do next, from measured results (V5 spec §13, §17, §19). The full
 * keyboard always stays: the options are recalibrating, larger keys on the same
 * layout, or a larger display / sitting closer — never fewer or grouped keys.
 * Goals, not guarantees: ≥ 95 % intended-key accuracy, ≤ 2 % wrong letters.
 */
export function recommendKeyboard(s: LabSummary): { mode: KeyboardAdvice; reason: string } {
  if (s.n < 10) return { mode: 'measure-more', reason: 'Too few measured prompts to judge — run at least one full A–Z pass.' };
  const acc = s.stage.committed;
  const wrongRate = s.wrongCommits / s.n;
  const pc = (v: number) => `${(v * 100).toFixed(0)} %`;
  if (acc >= 0.95 && wrongRate <= 0.02) return { mode: 'direct', reason: `Direct typing reached ${pc(acc)} with ${pc(wrongRate)} wrong letters.` };
  const fails = s.n - s.failures.ok;
  const estimation = s.failures.estimation;
  // Gaze was on the key but software chose another: a selection/dwell defect, not a gaze problem.
  if (s.failures.selection + s.failures.dwell > Math.max(1, 0.2 * s.n))
    return { mode: 'selection-bug', reason: `${s.failures.selection + s.failures.dwell} prompts had the gaze on the right key but another key was highlighted/committed — export the JSON; this is a selection defect.` };
  const half = s.keyPx ? Math.min(s.keyPx.w, s.keyPx.h) / 2 : null;
  const biasX = Math.abs(s.x?.biasPx ?? 0);
  const biasY = Math.abs(s.y?.biasPx ?? 0);
  if (half && estimation >= fails / 2 && (biasX > 0.4 * half || biasY > 0.4 * half || s.x?.verdict === 'compressed' || s.y?.verdict === 'compressed'))
    return { mode: 'recalibrate', reason: `Gaze is systematically off (bias ${Math.round(biasX)} px horizontally, ${Math.round(biasY)} px vertically) — recalibrate or use Adjust.` };
  if (half && s.p95ErrorPx !== null && s.p95ErrorPx > 1.6 * half) {
    const factor = s.p95ErrorPx / half;
    return {
      mode: 'larger-display',
      reason: `95 % of gaze samples are within ${Math.round(s.p95ErrorPx)} px, but a key is only ${Math.round(2 * half)} px — keys would need to be about ${factor.toFixed(1)}× larger. Use a larger display (or sit closer / improve lighting) rather than typing on keys smaller than the gaze error.`,
    };
  }
  return { mode: 'larger-keys', reason: `Direct typing reached ${pc(acc)} (${s.wrongCommits} wrong, ${s.missed} missed) — give the keyboard more height (Larger keys) and re-test.` };
}

/** Random order of `letters` repeated `reps` times, no immediate repeats. */
export function promptOrder(letters: string[], reps: number, rand: () => number = Math.random): string[] {
  const out: string[] = [];
  for (let r = 0; r < reps; r++) {
    const l = [...letters];
    for (let i = l.length - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      [l[i], l[j]] = [l[j], l[i]];
    }
    if (out.length && l[0] === out.at(-1) && l.length > 1) [l[0], l[1]] = [l[1], l[0]];
    out.push(...l);
  }
  return out;
}

export const TRANSITION_PAIRS: Array<[string, string]> = [
  ['Q', 'W'],
  ['E', 'R'],
  ['A', 'S'],
  ['D', 'F'],
  ['G', 'H'],
  ['N', 'M'],
];
