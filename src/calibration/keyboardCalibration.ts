/**
 * Keyboard-specific calibration (V4 spec §5–§7, V5 spec §6). The V5 plan is
 * described at planKeyboardCalibration; the V4 notes below still apply to the
 * verdict, refinement and regional correction.
 *
 *  Plan      5 fixation targets spread over the whole interactive region —
 *            two at the top (message / action bar), the outer keys of the
 *            bottom letter row and a key in the keyboard centre (the keyboard
 *            stays in its final position, visible under a translucent overlay)
 *            — + one short head-motion sweep (so the head-compensated and
 *            eye-only models can be compared), then validation on 5 OTHER
 *            keys, at least one per row.
 *            (Measured: fitting only inside the keyboard band compresses the
 *            vertical gain and was worse on the keys themselves — see README.)
 *  Verdict   a validation key passes when the median predicted gaze while the
 *            user looked at it lies inside that key's rectangle — the question
 *            that matters for typing — judged in px on both axes (not on a
 *            key-width-only radius).
 *  Refine    keys that fail add fit targets only in their own row (nearest
 *            unused keys), the model is refitted and the failed keys are
 *            validated again; up to two rounds (≥ 9 targets in total).
 *  Regional  an affine correction of the residual error over the keyboard,
 *  correction ridge-regularised towards "no correction", fitted on the
 *            validation keys. It is applied only if leave-one-key-out error
 *            improves, and the pass/fail verdict then uses the leave-one-out
 *            predictions — the correction is never judged on keys it was fitted to.
 */
import type { Point2 } from '../utils/gazeEstimator';
import type { Viewport } from '../utils/calibration';

/** A key rectangle in normalised viewport units. */
export interface KeyRectN {
  id: string;
  x: number;
  y: number;
  w: number;
  h: number;
}

export const keyCenter = (k: KeyRectN): Point2 => ({ x: k.x + k.w / 2, y: k.y + k.h / 2 });

/** Group keys into rows by vertical centre (top → bottom), each sorted left → right. */
export function keyRows(keys: KeyRectN[]): KeyRectN[][] {
  const sorted = [...keys].sort((a, b) => keyCenter(a).y - keyCenter(b).y);
  const rows: KeyRectN[][] = [];
  for (const k of sorted) {
    const row = rows.at(-1);
    if (row && Math.abs(keyCenter(row[0]).y - keyCenter(k).y) < Math.min(row[0].h, k.h) * 0.5) row.push(k);
    else rows.push([k]);
  }
  return rows.map((r) => r.sort((a, b) => a.x - b.x));
}

const nearestInRow = (row: KeyRectN[], fx: number, exclude: Set<string>): KeyRectN | null => {
  const x0 = row[0].x;
  const x1 = row.at(-1)!.x + row.at(-1)!.w;
  const want = x0 + (x1 - x0) * fx;
  return row.filter((k) => !exclude.has(k.id)).sort((a, b) => Math.abs(keyCenter(a).x - want) - Math.abs(keyCenter(b).x - want))[0] ?? null;
};

export interface KeyboardPlan {
  /** Fit targets: points (normalised), with the key they sit on when they are keys. */
  fit: Array<{ target: Point2; key?: KeyRectN }>;
  /** Centre of the keyboard for the head-motion sweep. */
  motion: Point2;
  validate: KeyRectN[];
}

/**
 * V5 plan over the whole interactive area (suggestion cards + full keyboard),
 * which stays visible and stationary:
 *   fit       top-left and top-right (points on the top row's centre line, 4 %
 *             inside the outer edges), bottom-left and bottom-right keys of the
 *             last row, and the centre key of the middle row;
 *   validate  one OTHER key per remaining row, alternating sides, including a
 *             suggestion card when the cards are part of `keys`.
 * Keys touched by a fit target are never used for validation.
 */
/** Number of fit targets of the keyboard plan (5 or 9). Mutable for benchmarks. */
export const KEYBOARD_PLAN = { fit: 5 as 5 | 9 };

export function planKeyboardCalibration(keys: KeyRectN[]): KeyboardPlan | null {
  const rows = keyRows(keys).filter((r) => r.length > 0);
  if (rows.length < 3 || keys.length < 12) return null;
  const used = new Set<string>();
  const pick = (row: KeyRectN[], fx: number) => {
    const k = nearestInRow(row, fx, used);
    if (k) used.add(k.id);
    return k;
  };
  const contains = (k: KeyRectN, p: Point2) => p.x >= k.x && p.x <= k.x + k.w && p.y >= k.y && p.y <= k.y + k.h;
  const x0 = Math.min(...keys.map((k) => k.x));
  const x1 = Math.max(...keys.map((k) => k.x + k.w));
  const top = rows[0];
  const bottom = rows.at(-1)!;
  const midRow = rows[Math.floor(rows.length / 2)];
  const topY = keyCenter(top[0]).y;
  const corner = (fx: number) => {
    const target = { x: x0 + (x1 - x0) * fx, y: topY };
    const key = top.find((k) => contains(k, target));
    if (key) used.add(key.id);
    return { target, ...(key ? { key } : {}) };
  };
  const asFit = (k: KeyRectN | null) => (k ? { target: keyCenter(k), key: k } : null);
  // 5 targets: top corners, bottom corners, centre. 9 targets add top-centre,
  // both ends of the middle row and bottom-centre (a 3 × 3 grid over the keyboard).
  const five = [corner(0.04), corner(0.96), asFit(pick(bottom, 0)), asFit(pick(bottom, 1)), asFit(pick(midRow, 0.5))];
  const extra = KEYBOARD_PLAN.fit === 9 ? [corner(0.5), asFit(pick(midRow, 0)), asFit(pick(midRow, 1)), asFit(pick(bottom, 0.5))] : [];
  const fit = [...five, ...extra].filter(
    (k): k is { target: Point2; key?: KeyRectN } => k !== null,
  );

  const pattern = [0.5, 0.72, 0.3, 0.75, 0.3, 0.7];
  const validate = rows
    .slice(0, -1)
    .map((r, i) => pick(r, pattern[i % pattern.length]))
    .filter((k): k is KeyRectN => k !== null)
    .slice(0, 6);
  const kb = {
    x0,
    x1,
    y0: Math.min(...keys.map((k) => k.y)),
    y1: Math.max(...keys.map((k) => k.y + k.h)),
  };
  return { fit, motion: { x: (kb.x0 + kb.x1) / 2, y: (kb.y0 + kb.y1) / 2 }, validate };
}

export interface KeyValidation {
  id: string;
  key: KeyRectN;
  /** Median prediction (normalised) while the user looked at this key. */
  median: Point2;
  /** Error of the median in px. */
  dxPx: number;
  dyPx: number;
  /** Spread of the per-frame predictions (px, RMS about the median). */
  spreadPx: number;
  n: number;
  /** Median inside the key rectangle. */
  hit: boolean;
  /** Median inside the central activation region (where V4 starts a dwell). */
  safe: boolean;
}

export interface KeyboardVerdict {
  keys: KeyValidation[];
  pass: boolean;
  /** Keys whose median missed the key. */
  weak: string[];
  /** Rows (0 = top) containing a weak key. */
  weakRows: number[];
  meanErrorPx: number;
  /** Median |horizontal| and |vertical| error of the key medians (px). */
  medianDxPx: number;
  medianDyPx: number;
  hitRate: number;
  safeRate: number;
}

const median = (v: number[]) => {
  const s = [...v].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

export function validateKey(key: KeyRectN, predictions: Point2[], vp: Viewport, safeZone = 0.8): KeyValidation | null {
  if (predictions.length < 3) return null;
  const m = { x: median(predictions.map((p) => p.x)), y: median(predictions.map((p) => p.y)) };
  return judgeKey(key, m, predictions, vp, safeZone);
}

function judgeKey(key: KeyRectN, m: Point2, predictions: Point2[], vp: Viewport, safeZone: number): KeyValidation {
  const c = keyCenter(key);
  const dxPx = (m.x - c.x) * vp.width;
  const dyPx = (m.y - c.y) * vp.height;
  const hw = (key.w * vp.width) / 2;
  const hh = (key.h * vp.height) / 2;
  const spreadPx = Math.sqrt(predictions.reduce((s, p) => s + ((p.x - m.x) * vp.width) ** 2 + ((p.y - m.y) * vp.height) ** 2, 0) / predictions.length);
  return {
    id: key.id,
    key,
    median: m,
    dxPx,
    dyPx,
    spreadPx,
    n: predictions.length,
    hit: Math.abs(dxPx) <= hw && Math.abs(dyPx) <= hh,
    safe: Math.abs(dxPx) <= hw * safeZone && Math.abs(dyPx) <= hh * safeZone,
  };
}

export function keyboardVerdict(results: KeyValidation[], allKeys: KeyRectN[]): KeyboardVerdict {
  const rows = keyRows(allKeys);
  const rowOf = (id: string) => rows.findIndex((r) => r.some((k) => k.id === id));
  const weak = results.filter((r) => !r.hit).map((r) => r.id);
  const n = Math.max(results.length, 1);
  return {
    keys: results,
    pass: results.length >= 3 && weak.length === 0,
    weak,
    weakRows: [...new Set(weak.map(rowOf))].filter((r) => r >= 0).sort(),
    meanErrorPx: results.reduce((s, r) => s + Math.hypot(r.dxPx, r.dyPx), 0) / n,
    medianDxPx: results.length ? median(results.map((r) => Math.abs(r.dxPx))) : 0,
    medianDyPx: results.length ? median(results.map((r) => Math.abs(r.dyPx))) : 0,
    hitRate: results.filter((r) => r.hit).length / n,
    safeRate: results.filter((r) => r.safe).length / n,
  };
}

/** Extra fit keys for the weak keys: the nearest unused keys in the same row (≤ 2 per weak key). */
/** Extra fit keys near each weak key: unused keys of its row first, then of the neighbouring rows. */
export function refinementKeys(weakIds: string[], allKeys: KeyRectN[], used: Set<string>, max = 4): KeyRectN[] {
  const rows = keyRows(allKeys);
  const out = new Map<string, KeyRectN>();
  for (const id of weakIds) {
    const row = rows.find((r) => r.some((k) => k.id === id));
    const weak = allKeys.find((k) => k.id === id);
    if (!row || !weak) continue;
    const c = keyCenter(weak);
    const free = (k: KeyRectN) => k.id !== id && !used.has(k.id) && !out.has(k.id);
    const same = row.filter(free).sort((a, b) => Math.abs(keyCenter(a).x - c.x) - Math.abs(keyCenter(b).x - c.x));
    // A short row (e.g. the three suggestion cards) may have no unused key left: then
    // take the nearest unused keys of the neighbouring rows, still close to the weak key.
    const ri = rows.indexOf(row);
    const near = [rows[ri - 1], rows[ri + 1]]
      .filter((r): r is KeyRectN[] => !!r)
      .flat()
      .filter(free)
      .sort((a, b) => Math.hypot(keyCenter(a).x - c.x, keyCenter(a).y - c.y) - Math.hypot(keyCenter(b).x - c.x, keyCenter(b).y - c.y));
    [...same, ...near].slice(0, 2).forEach((k) => out.set(k.id, k));
  }
  return [...out.values()].slice(0, max);
}

// ---------------------------------------------------------------------------
// Regional (affine) residual correction with leave-one-key-out acceptance
// ---------------------------------------------------------------------------

/** p' = p + [wx·φ, wy·φ], φ = [1, x − 0.5, y − 0.5] (normalised units). */
export interface RegionalCorrection {
  wx: [number, number, number];
  wy: [number, number, number];
}

export function applyRegional(c: RegionalCorrection | null | undefined, p: Point2): Point2 {
  if (!c) return p;
  const phi = [1, p.x - 0.5, p.y - 0.5];
  return { x: p.x + c.wx[0] * phi[0] + c.wx[1] * phi[1] + c.wx[2] * phi[2], y: p.y + c.wy[0] * phi[0] + c.wy[1] * phi[1] + c.wy[2] * phi[2] };
}

/** Ridge penalty on the slope terms (normalised units); the offset is only lightly penalised. */
const SLOPE_LAMBDA = 0.02;
const OFFSET_LAMBDA = 1e-4;

function solve3(A: number[][], b: number[]): number[] {
  // Gaussian elimination for a 3×3 system.
  const M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < 3; c++) {
    let piv = c;
    for (let r = c + 1; r < 3; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
    [M[c], M[piv]] = [M[piv], M[c]];
    if (Math.abs(M[c][c]) < 1e-12) return [0, 0, 0];
    for (let r = 0; r < 3; r++) {
      if (r === c) continue;
      const f = M[r][c] / M[c][c];
      for (let k = c; k < 4; k++) M[r][k] -= f * M[c][k];
    }
  }
  return [M[0][3] / M[0][0], M[1][3] / M[1][1], M[2][3] / M[2][2]];
}

/** Fit the correction from (predicted median → key centre) pairs. */
export function fitRegional(pairs: Array<{ from: Point2; to: Point2 }>, slopes = true): RegionalCorrection {
  const A = [
    [OFFSET_LAMBDA, 0, 0],
    [0, slopes ? SLOPE_LAMBDA : 1e9, 0],
    [0, 0, slopes ? SLOPE_LAMBDA : 1e9],
  ];
  const bx = [0, 0, 0];
  const by = [0, 0, 0];
  for (const { from, to } of pairs) {
    const phi = [1, from.x - 0.5, from.y - 0.5];
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) A[i][j] += phi[i] * phi[j];
      bx[i] += phi[i] * (to.x - from.x);
      by[i] += phi[i] * (to.y - from.y);
    }
  }
  return { wx: solve3(A, bx) as [number, number, number], wy: solve3(A, by) as [number, number, number] };
}

export interface RegionalResult {
  /** The correction to use, or null when it did not improve held-out error. */
  correction: RegionalCorrection | null;
  kind: 'none' | 'offset' | 'affine';
  /** Mean leave-one-key-out error (px) without / with the chosen correction. */
  looBeforePx: number;
  looAfterPx: number;
  /** Validation judged on leave-one-key-out corrected medians (honest held-out verdict). */
  heldOut: KeyValidation[];
}

/**
 * Decide whether a residual correction helps on keys it was not fitted to.
 * Needs ≥ 4 validation keys; candidates: offset-only and affine.
 */
export function chooseRegional(results: KeyValidation[], vp: Viewport, predictionsById: Map<string, Point2[]>, safeZone = 0.8): RegionalResult {
  const none: RegionalResult = {
    correction: null,
    kind: 'none',
    looBeforePx: results.reduce((s, r) => s + Math.hypot(r.dxPx, r.dyPx), 0) / Math.max(results.length, 1),
    looAfterPx: NaN,
    heldOut: results,
  };
  if (results.length < 4) return none;
  const pairs = results.map((r) => ({ id: r.id, from: r.median, to: keyCenter(r.key) }));
  const evalKind = (slopes: boolean) => {
    const held: KeyValidation[] = [];
    for (const r of results) {
      const c = fitRegional(
        pairs.filter((p) => p.id !== r.id),
        slopes,
      );
      const preds = (predictionsById.get(r.id) ?? [r.median]).map((p) => applyRegional(c, p));
      const m = applyRegional(c, r.median);
      held.push(judgeKey(r.key, m, preds, vp, safeZone));
    }
    const err = held.reduce((s, h) => s + Math.hypot(h.dxPx, h.dyPx), 0) / held.length;
    return { held, err, hits: held.filter((h) => h.hit).length };
  };
  const baseHits = results.filter((r) => r.hit).length;
  const options = [
    { kind: 'offset' as const, slopes: false, ...evalKind(false) },
    { kind: 'affine' as const, slopes: true, ...evalKind(true) },
  ].filter((o) => o.err < none.looBeforePx * 0.9 && o.hits >= baseHits);
  if (!options.length) return none;
  const best = options.sort((a, b) => a.err - b.err)[0];
  return {
    correction: fitRegional(pairs, best.slopes),
    kind: best.kind,
    looBeforePx: none.looBeforePx,
    looAfterPx: best.err,
    heldOut: best.held,
  };
}
