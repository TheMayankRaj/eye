/**
 * Accuracy-lab metrics. Pure functions over recorded samples/events so they
 * can be unit tested; every reported number comes from recorded data.
 */
import type { Point2 } from '../utils/gazeEstimator';
import { median } from '../utils/smoothing';

export interface FixationSampleRecord {
  t: number;
  /** Filtered gaze (px) or null when unavailable. */
  point: Point2 | null;
  status: string;
  yaw?: number;
  pitch?: number;
  tx?: number;
  tz?: number;
}

export interface FixationMetrics {
  samples: number;
  validFraction: number;
  meanErrorPx: number;
  medianErrorPx: number;
  rmseErrorPx: number;
  normalizedErrorPct: number;
  stabilityPx: number;
  driftPx: number;
  hitRate: number;
  yawRangeDeg: number;
  pitchRangeDeg: number;
  txRangeCm: number;
  tzRangeCm: number;
}

const range = (v: number[]) => (v.length ? Math.max(...v) - Math.min(...v) : 0);

export function fixationMetrics(
  records: FixationSampleRecord[],
  target: Point2,
  key: { w: number; h: number },
  diag: number,
): FixationMetrics {
  const valid = records.filter((r) => r.point && r.status !== 'blink' && r.status !== 'no-face');
  const errs = valid.map((r) => Math.hypot(r.point!.x - target.x, r.point!.y - target.y));
  const mean = errs.reduce((s, e) => s + e, 0) / Math.max(errs.length, 1);
  const cx = valid.reduce((s, r) => s + r.point!.x, 0) / Math.max(valid.length, 1);
  const cy = valid.reduce((s, r) => s + r.point!.y, 0) / Math.max(valid.length, 1);
  const stability = Math.sqrt(valid.reduce((s, r) => s + (r.point!.x - cx) ** 2 + (r.point!.y - cy) ** 2, 0) / Math.max(valid.length, 1));
  let drift = 0;
  if (valid.length > 4) {
    const t0 = valid[0].t;
    const t1 = valid[valid.length - 1].t;
    const first = valid.filter((r) => r.t - t0 <= 1000);
    const last = valid.filter((r) => t1 - r.t <= 1000);
    const c = (rs: FixationSampleRecord[]) => ({ x: median(rs.map((r) => r.point!.x)), y: median(rs.map((r) => r.point!.y)) });
    const a = c(first);
    const b = c(last);
    drift = Math.hypot(b.x - a.x, b.y - a.y);
  }
  const hits = valid.filter((r) => Math.abs(r.point!.x - target.x) <= key.w / 2 && Math.abs(r.point!.y - target.y) <= key.h / 2).length;
  const deg = 180 / Math.PI;
  const num = (k: 'yaw' | 'pitch' | 'tx' | 'tz') => records.map((r) => r[k]).filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
  return {
    samples: records.length,
    validFraction: records.length ? valid.length / records.length : 0,
    meanErrorPx: mean,
    medianErrorPx: median(errs) || 0,
    rmseErrorPx: Math.sqrt(errs.reduce((s, e) => s + e * e, 0) / Math.max(errs.length, 1)),
    normalizedErrorPct: (mean / diag) * 100,
    stabilityPx: stability,
    driftPx: drift,
    hitRate: valid.length ? hits / valid.length : 0,
    yawRangeDeg: range(num('yaw')) * deg,
    pitchRangeDeg: range(num('pitch')) * deg,
    txRangeCm: range(num('tx')),
    tzRangeCm: range(num('tz')),
  };
}

export interface SelectionEvent {
  t: number;
  /** 'char:a', 'space', 'backspace', 'shift', … */
  key: string;
  /** For backspace: the character that was deleted and its index in the text. */
  removedChar?: string;
  removedIndex?: number;
}

export interface Alignment {
  distance: number;
  matches: number;
  substitutions: Array<[string, string]>;
  insertions: number;
  deletions: number;
}

/** Levenshtein alignment of intended vs typed text with operation counts. */
export function align(intended: string, typed: string): Alignment {
  const a = intended;
  const b = typed;
  const D = Array.from({ length: a.length + 1 }, (_, i) => Array.from({ length: b.length + 1 }, (_, j) => (i === 0 ? j : j === 0 ? i : 0)));
  for (let i = 1; i <= a.length; i++)
    for (let j = 1; j <= b.length; j++)
      D[i][j] = Math.min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
  let i = a.length;
  let j = b.length;
  const out: Alignment = { distance: D[a.length][b.length], matches: 0, substitutions: [], insertions: 0, deletions: 0 };
  while (i > 0 || j > 0) {
    if (i > 0 && j > 0 && D[i][j] === D[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1)) {
      if (a[i - 1] === b[j - 1]) out.matches++;
      else out.substitutions.push([a[i - 1], b[j - 1]]);
      i--;
      j--;
    } else if (j > 0 && D[i][j] === D[i][j - 1] + 1) {
      out.insertions++;
      j--;
    } else {
      out.deletions++;
      i--;
    }
  }
  return out;
}

const QWERTY_ROWS = ['qwertyuiop', 'asdfghjkl', 'zxcvbnm'];
/** True if two letters are horizontally or diagonally adjacent on QWERTY. */
export function qwertyAdjacent(x: string, y: string): boolean {
  const pos = (c: string) => {
    for (let r = 0; r < 3; r++) {
      const i = QWERTY_ROWS[r].indexOf(c);
      if (i >= 0) return { r, c: i + r * 0.5 };
    }
    return null;
  };
  const p = pos(x.toLowerCase());
  const q = pos(y.toLowerCase());
  if (!p || !q || x.toLowerCase() === y.toLowerCase()) return false;
  return Math.abs(p.r - q.r) <= 1 && Math.abs(p.c - q.c) <= 1.01;
}

export interface TypingMetrics {
  intended: string;
  typed: string;
  characterAccuracy: number;
  characterErrorRate: number;
  correctChars: number;
  incorrectSelections: number;
  missedSelections: number;
  accidentalActivations: number;
  adjacentKeyErrors: number;
  corrections: number;
  totalSelections: number;
  durationSec: number;
  charsPerMinute: number;
  wordsPerMinute: number;
}

const TEXT_KEYS = /^(char:|space$|backspace$|suggestion:)/;

export function typingMetrics(intended: string, typed: string, events: SelectionEvent[]): TypingMetrics {
  const a = intended.toLowerCase().trim();
  const b = typed.toLowerCase().replace(/\s+/g, ' ').trim();
  const al = align(a, b);
  const corrections = events.filter((e) => e.key === 'backspace').length;
  const nonText = events.filter((e) => !TEXT_KEYS.test(e.key)).length;
  const durationMs = events.length > 1 ? events[events.length - 1].t - events[0].t : 0;
  const minutes = durationMs / 60000;
  const cpm = minutes > 0 ? al.matches / minutes : 0;
  return {
    intended: a,
    typed: b,
    characterAccuracy: a.length ? Math.max(0, 1 - al.distance / a.length) : 0,
    characterErrorRate: a.length ? al.distance / a.length : 0,
    correctChars: al.matches,
    incorrectSelections: al.substitutions.length + corrections,
    missedSelections: al.deletions,
    accidentalActivations: al.insertions + nonText,
    adjacentKeyErrors:
      al.substitutions.filter(([x, y]) => qwertyAdjacent(x, y)).length +
      events.filter((e) => e.key === 'backspace' && e.removedChar && e.removedIndex !== undefined && a[e.removedIndex] && qwertyAdjacent(a[e.removedIndex], e.removedChar)).length,
    corrections,
    totalSelections: events.length,
    durationSec: durationMs / 1000,
    charsPerMinute: cpm,
    wordsPerMinute: cpm / 5,
  };
}
