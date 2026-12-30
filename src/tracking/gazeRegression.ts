/**
 * Personalised gaze regression: per-frame features → normalised screen position.
 *
 * Two model families compete under the same cross-validation:
 *
 * Geometric (V3, head-aware by construction — see geometricGaze.ts)
 *   geo       φ = [1, rayX, rayY, openness]         (3 inputs, works from 5 targets)
 *   geo-poly  geo + rayX², rayY², rayX·rayY          (needs ≥ 8 targets)
 *   The eye-rotation gains (k, kv) are chosen from a small grid together with λ.
 *
 * Eye-only (V4 head-compensation ablation)
 *   eye       φ = [1, h, v, openness] (eye-in-image features only, no head terms)
 *   Chosen only if every head-aware candidate is > 5 % worse under the same
 *   cross-validation, i.e. head compensation is switched off when it is measured
 *   to hurt (spec §7) and kept on ties.
 *
 * Raw-feature regression (V2)
 *   linear    φ = [1, eye features…, yaw, pitch, roll, tx, ty, tz]
 *   poly      linear + per-eye h², v², h·v + head×eye interactions
 *   poly-rbf  poly + Gaussian-RBF kernel-ridge correction of the residuals
 *   These learn head compensation from data, so they need many targets and
 *   head-movement sessions (Precision calibration).
 *
 * Every candidate is scored by **leave-one-target-out cross-validation** (all
 * samples of a held-out target — neutral and head-movement — are removed
 * together). The simplest candidate within 5% of the best CV error is chosen,
 * so a complex model is never fitted to too few targets.
 */
import { solveLinearSystem } from '../utils/calibration';
import type { Point2 } from '../utils/gazeEstimator';
import type { FrameFeatures } from './eyeFeatureExtractor';
import { geoFeatures, PRIOR_GAIN, type GeoParams } from './geometricGaze';

export type EyeSet = 'both' | 'left' | 'right';
export type ModelKind = 'geo' | 'geo-poly' | 'eye' | 'linear' | 'poly' | 'poly-rbf' | 'app' | 'app-poly';

/**
 * Simplest first: used to break near-ties in cross-validated error. The
 * appearance family (engine B, a CNN on every frame) comes last, so it is only
 * chosen when its held-out error beats every landmark model by more than 5 %.
 */
export const MODEL_ORDER: ModelKind[] = ['geo', 'geo-poly', 'eye', 'linear', 'poly', 'poly-rbf', 'app', 'app-poly'];

export interface TrainingSample {
  features: FrameFeatures;
  /** Normalised viewport target (0–1). */
  target: Point2;
  /** Cross-validation fold: the target identity. */
  fold: string;
  /** Weighting group: target + session (neutral / head movement). */
  group: string;
}

export interface ModelCandidate {
  kind: ModelKind;
  lambda: number;
  cvError: number;
  k?: number;
  kv?: number;
  /** Appearance family: head-pose input variant of engine B. */
  variant?: number;
}

export interface GazeModel {
  eyeSet: EyeSet;
  kind: ModelKind;
  lambda: number;
  mean: number[];
  std: number[];
  wx: number[];
  wy: number[];
  rbf: { centers: number[][]; ax: number[]; ay: number[]; sigma: number } | null;
  /** Eye-rotation gains of the geometric family (null for raw-feature models). */
  geo: GeoParams | null;
  /** Cross-validated RMS error as a fraction of the screen diagonal. */
  cvError: number;
  candidates: ModelCandidate[];
  /** Appearance family: the engine-B head-pose variant the model was fitted on. */
  appVariant?: number;
}

const LAMBDAS = [0.03, 0.3, 3, 30];
const GEO_LAMBDAS = [0.01, 0.1, 1];
const GEO_GAINS = [1.7, 2.1, 2.5, 3.0, 3.6];
const GEO_V_RATIOS = [0.7, 1, 1.4];
const EYE_FLOOR = [0.004, 0.004, 0.004];
// Floors stop a pose dimension that barely varied during calibration from being
// amplified by standardisation (it is then shrunk by the ridge penalty instead
// of extrapolating wildly): ~2.3° for angles, 1.5 cm sideways/vertical, 2.5 cm distance.
const HEAD_FLOOR = [0.04, 0.04, 0.04, 1.5, 1.5, 2.5];
const GEO_FLOOR = [0.3, 0.3, 0.004];

const APP_FLOOR = [0.5, 0.5, 1.5, 1.5];

export const MIN_ROWS = { raw: 40, geo: 20 };
export const MIN_TARGETS = { raw: 6, geo: 4, geoPoly: 8 };

/** Raw feature vector for an eye set, or null if a required eye is missing. */
export function rawFeatures(f: FrameFeatures, eyeSet: EyeSet): number[] | null {
  const eyes = eyeSet === 'both' ? [f.left, f.right] : eyeSet === 'left' ? [f.left] : [f.right];
  const out: number[] = [];
  for (const e of eyes) {
    if (!e) return null;
    out.push(e.h, e.v, e.openness);
  }
  const p = f.pose;
  out.push(p.yaw, p.pitch, p.roll, p.tx, p.ty, p.tz);
  return out;
}

const nEyes = (s: EyeSet) => (s === 'both' ? 2 : 1);

/** Basis expansion of the raw-feature family. */
export function expand(z: number[], kind: ModelKind, eyes: number): number[] {
  const phi = [1, ...z];
  if (kind === 'linear') return phi;
  const head = eyes * 3;
  const yaw = z[head];
  const pitch = z[head + 1];
  const tz = z[head + 5];
  for (let e = 0; e < eyes; e++) {
    const h = z[e * 3];
    const v = z[e * 3 + 1];
    phi.push(h * h, v * v, h * v, h * yaw, v * pitch, h * tz, v * tz);
  }
  return phi;
}

/** Basis expansion of the geometric family. */
export function expandGeo(z: number[], kind: ModelKind): number[] {
  const phi = [1, z[0], z[1], z[2]];
  if (kind === 'geo-poly') phi.push(z[0] * z[0], z[1] * z[1], z[0] * z[1]);
  return phi;
}

const isGeo = (k: ModelKind) => k === 'geo' || k === 'geo-poly';

/** Eye-only features [h, v, openness] (eyes averaged for 'both'). */
export function eyeOnlyFeatures(f: FrameFeatures, eyeSet: EyeSet): number[] | null {
  const eyes = eyeSet === 'both' ? [f.left, f.right] : eyeSet === 'left' ? [f.left] : [f.right];
  let h = 0;
  let v = 0;
  let o = 0;
  for (const e of eyes) {
    if (!e) return null;
    h += e.h / eyes.length;
    v += e.v / eyes.length;
    o += e.openness / eyes.length;
  }
  return [h, v, o];
}

const standardize = (raw: number[], mean: number[], std: number[]) => raw.map((v, i) => (v - mean[i]) / std[i]);
const dot = (a: number[], b: number[]) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
};

interface Gram {
  A: Float64Array; // d×d (upper triangle)
  bx: Float64Array;
  by: Float64Array;
}

function emptyGram(d: number): Gram {
  return { A: new Float64Array(d * d), bx: new Float64Array(d), by: new Float64Array(d) };
}

function addToGram(g: Gram, phi: number[], t: Point2, w: number) {
  const d = phi.length;
  for (let a = 0; a < d; a++) {
    const pa = phi[a] * w;
    g.bx[a] += pa * t.x;
    g.by[a] += pa * t.y;
    for (let b = a; b < d; b++) g.A[a * d + b] += pa * phi[b];
  }
}

function solveGram(total: Gram, minus: Gram | null, lambda: number, d: number): { wx: number[]; wy: number[] } {
  const A: number[][] = [];
  for (let a = 0; a < d; a++) {
    A.push(new Array<number>(d));
    for (let b = 0; b < d; b++) {
      const [i, j] = a <= b ? [a, b] : [b, a];
      A[a][b] = total.A[i * d + j] - (minus ? minus.A[i * d + j] : 0);
    }
    if (a > 0) A[a][a] += lambda;
    else A[a][a] += 1e-9;
  }
  const bx = Array.from(total.bx, (v, i) => v - (minus ? minus.bx[i] : 0));
  const by = Array.from(total.by, (v, i) => v - (minus ? minus.by[i] : 0));
  return { wx: solveLinearSystem(A, bx), wy: solveLinearSystem(A, by) };
}

const rbfKernel = (a: number[], b: number[], sigma: number) => {
  let d2 = 0;
  for (let i = 0; i < a.length; i++) d2 += (a[i] - b[i]) ** 2;
  return Math.exp(-d2 / (2 * sigma * sigma));
};

function fitRbf(points: Array<{ z: number[]; rx: number; ry: number }>, sigma: number, lambda = 0.05) {
  const m = points.length;
  const K = points.map((p) => points.map((q) => rbfKernel(p.z, q.z, sigma)));
  for (let i = 0; i < m; i++) K[i][i] += lambda;
  const Kc = K.map((r) => [...r]);
  return {
    centers: points.map((p) => p.z),
    ax: solveLinearSystem(K, points.map((p) => p.rx)),
    ay: solveLinearSystem(Kc, points.map((p) => p.ry)),
    sigma,
  };
}

function rbfPredict(rbf: NonNullable<GazeModel['rbf']>, z: number[]): Point2 {
  let x = 0;
  let y = 0;
  for (let j = 0; j < rbf.centers.length; j++) {
    const k = rbfKernel(z, rbf.centers[j], rbf.sigma);
    x += rbf.ax[j] * k;
    y += rbf.ay[j] * k;
  }
  return { x, y };
}

export type ModelFamily = 'geo' | 'raw' | 'eye' | 'app';

export interface FitContext {
  /** Viewport aspect used to measure error in pixel-proportional units. */
  aspect: number;
  /** Restrict the candidate families (default: geo + raw). */
  families?: ModelFamily[];
  /**
   * Minimum rows for the geometric / eye / appearance families (default MIN_ROWS.geo).
   * Lower when each row is already a robust aggregate of many frames.
   */
  minRowsGeo?: number;
}

/**
 * Engine-B features: the appearance gaze ray projected to the screen plane at
 * the measured head distance, plus head position. [D·x/|z|, D·y/|z|, tx, ty].
 * Signs/scales are learned by the personal ridge mapping.
 */
export function appearanceFeatures(f: FrameFeatures, variant: number): number[] | null {
  const a = f.appearance;
  if (!a || a.variant !== variant) return null;
  const [x, y, z] = a.gaze;
  const dz = Math.max(Math.abs(z), 0.3);
  const D = Math.abs(f.pose.tz) > 1 ? Math.abs(f.pose.tz) : 60;
  return [(D * x) / dz, (D * y) / dz, f.pose.tx, f.pose.ty];
}

const appBasis = (z: number[], kind: ModelKind) => {
  const phi = [1, z[0], z[1], z[2], z[3]];
  if (kind === 'app-poly') phi.push(z[0] * z[0], z[1] * z[1], z[0] * z[1]);
  return phi;
};

/** Error in screen-diagonal units between two normalised points. */
export function diagError(p: Point2, t: Point2, aspect: number): number {
  const w = aspect / Math.hypot(aspect, 1);
  const h = 1 / Math.hypot(aspect, 1);
  return Math.hypot((p.x - t.x) * w, (p.y - t.y) * h);
}

// ---------------------------------------------------------------------------
// Shared design / cross-validation helpers
// ---------------------------------------------------------------------------

interface Row {
  raw: number[];
  s: TrainingSample;
}

interface Design {
  rows: Row[];
  mean: number[];
  std: number[];
  Z: number[][];
  W: number[];
  folds: string[];
  foldIdx: Map<string, number[]>;
}

function buildDesign(samples: TrainingSample[], feature: (f: FrameFeatures) => number[] | null, floors: number[]): Design | null {
  const rows: Row[] = [];
  for (const s of samples) {
    const raw = feature(s.features);
    if (raw && raw.every(Number.isFinite)) rows.push({ raw, s });
  }
  if (rows.length === 0) return null;
  const dim = rows[0].raw.length;
  const mean = new Array<number>(dim).fill(0);
  for (const r of rows) r.raw.forEach((v, i) => (mean[i] += v / rows.length));
  const std = mean.map((m, i) => Math.max(Math.sqrt(rows.reduce((s, r) => s + (r.raw[i] - m) ** 2, 0) / rows.length), floors[i] ?? 1e-6));
  const Z = rows.map((r) => standardize(r.raw, mean, std));

  // Equal total weight per (target, session) group, mean weight 1.
  const groupCount = new Map<string, number>();
  rows.forEach((r) => groupCount.set(r.s.group, (groupCount.get(r.s.group) ?? 0) + 1));
  const rawW = rows.map((r) => 1 / groupCount.get(r.s.group)!);
  const wScale = rows.length / rawW.reduce((a, b) => a + b, 0);
  const W = rawW.map((w) => w * wScale);

  const foldIdx = new Map<string, number[]>();
  rows.forEach((r, i) => {
    const list = foldIdx.get(r.s.fold) ?? [];
    list.push(i);
    foldIdx.set(r.s.fold, list);
  });
  return { rows, mean, std, Z, W, folds: [...foldIdx.keys()], foldIdx };
}

function grams(design: Design, Phi: number[][]) {
  const d = Phi[0].length;
  const total = emptyGram(d);
  const byFold = new Map<string, Gram>();
  design.rows.forEach((r, i) => {
    addToGram(total, Phi[i], r.s.target, design.W[i]);
    const g = byFold.get(r.s.fold) ?? emptyGram(d);
    addToGram(g, Phi[i], r.s.target, design.W[i]);
    byFold.set(r.s.fold, g);
  });
  return { total, byFold, d };
}

/** Leave-one-target-out CV RMS error (diagonal units) for each λ. */
function ridgeCv(design: Design, Phi: number[][], lambdas: number[], aspect: number): Array<{ lambda: number; cvError: number }> {
  const { total, byFold, d } = grams(design, Phi);
  const out: Array<{ lambda: number; cvError: number }> = [];
  for (const lambda of lambdas) {
    let mse = 0;
    try {
      for (const f of design.folds) {
        const { wx, wy } = solveGram(total, byFold.get(f)!, lambda, d);
        const idxs = design.foldIdx.get(f)!;
        let se = 0;
        for (const i of idxs) se += diagError({ x: dot(Phi[i], wx), y: dot(Phi[i], wy) }, design.rows[i].s.target, aspect) ** 2;
        mse += se / idxs.length;
      }
    } catch {
      continue;
    }
    const cvError = Math.sqrt(mse / design.folds.length);
    if (Number.isFinite(cvError)) out.push({ lambda, cvError });
  }
  return out;
}

// ---------------------------------------------------------------------------
// Families
// ---------------------------------------------------------------------------

interface FamilyFit {
  candidates: ModelCandidate[];
  build: (c: ModelCandidate) => GazeModel;
}

function fitGeoFamily(samples: TrainingSample[], eyeSet: EyeSet, ctx: FitContext): FamilyFit | null {
  const candidates: ModelCandidate[] = [];
  const designs = new Map<string, Design>();
  for (const k of GEO_GAINS) {
    for (const ratio of GEO_V_RATIOS) {
      const geo = { k, kv: k * ratio };
      const design = buildDesign(samples, (f) => geoFeatures(f, eyeSet, geo), GEO_FLOOR);
      if (!design || design.rows.length < (ctx.minRowsGeo ?? MIN_ROWS.geo) || design.folds.length < MIN_TARGETS.geo) continue;
      designs.set(`${k}:${geo.kv}`, design);
      const kinds: ModelKind[] = design.folds.length >= MIN_TARGETS.geoPoly ? ['geo', 'geo-poly'] : ['geo'];
      for (const kind of kinds) {
        const Phi = design.Z.map((z) => expandGeo(z, kind));
        for (const r of ridgeCv(design, Phi, GEO_LAMBDAS, ctx.aspect)) candidates.push({ kind, lambda: r.lambda, cvError: r.cvError, k, kv: geo.kv });
      }
    }
  }
  if (!candidates.length) return null;
  return {
    candidates,
    build: (c) => {
      const design = designs.get(`${c.k}:${c.kv}`)!;
      const Phi = design.Z.map((z) => expandGeo(z, c.kind));
      const { total, d } = grams(design, Phi);
      const { wx, wy } = solveGram(total, null, c.lambda, d);
      return {
        eyeSet,
        kind: c.kind,
        lambda: c.lambda,
        mean: design.mean,
        std: design.std,
        wx,
        wy,
        rbf: null,
        geo: { k: c.k!, kv: c.kv! },
        cvError: c.cvError,
        candidates: [],
      };
    },
  };
}

function fitEyeFamily(samples: TrainingSample[], eyeSet: EyeSet, ctx: FitContext): FamilyFit | null {
  const design = buildDesign(samples, (f) => eyeOnlyFeatures(f, eyeSet), EYE_FLOOR);
  if (!design || design.rows.length < (ctx.minRowsGeo ?? MIN_ROWS.geo) || design.folds.length < MIN_TARGETS.geo) return null;
  const Phi = design.Z.map((z) => expandGeo(z, 'geo'));
  const candidates: ModelCandidate[] = ridgeCv(design, Phi, GEO_LAMBDAS, ctx.aspect).map((r) => ({ kind: 'eye', lambda: r.lambda, cvError: r.cvError }));
  if (!candidates.length) return null;
  return {
    candidates,
    build: (c) => {
      const { total, d } = grams(design, Phi);
      const { wx, wy } = solveGram(total, null, c.lambda, d);
      return { eyeSet, kind: 'eye', lambda: c.lambda, mean: design.mean, std: design.std, wx, wy, rbf: null, geo: null, cvError: c.cvError, candidates: [] };
    },
  };
}

function fitAppFamily(samples: TrainingSample[], ctx: FitContext): FamilyFit | null {
  const variants = [...new Set(samples.map((s) => s.features.appearance?.variant).filter((v): v is number => v !== undefined))];
  const candidates: ModelCandidate[] = [];
  const designs = new Map<number, Design>();
  for (const v of variants) {
    const design = buildDesign(samples, (f) => appearanceFeatures(f, v), APP_FLOOR);
    if (!design || design.rows.length < (ctx.minRowsGeo ?? MIN_ROWS.geo) || design.folds.length < MIN_TARGETS.geo) continue;
    designs.set(v, design);
    const kinds: ModelKind[] = design.folds.length >= MIN_TARGETS.geoPoly ? ['app', 'app-poly'] : ['app'];
    for (const kind of kinds) {
      const Phi = design.Z.map((z) => appBasis(z, kind));
      for (const r of ridgeCv(design, Phi, GEO_LAMBDAS, ctx.aspect)) candidates.push({ kind, lambda: r.lambda, cvError: r.cvError, variant: v });
    }
  }
  if (!candidates.length) return null;
  return {
    candidates,
    build: (c) => {
      const design = designs.get(c.variant!)!;
      const Phi = design.Z.map((z) => appBasis(z, c.kind));
      const { total, d } = grams(design, Phi);
      const { wx, wy } = solveGram(total, null, c.lambda, d);
      return { eyeSet: 'both', kind: c.kind, lambda: c.lambda, mean: design.mean, std: design.std, wx, wy, rbf: null, geo: null, cvError: c.cvError, candidates: [], appVariant: c.variant };
    },
  };
}

function fitRawFamily(samples: TrainingSample[], eyeSet: EyeSet, ctx: FitContext): FamilyFit | null {
  const eyes = nEyes(eyeSet);
  const floors = [...Array.from({ length: eyes }, () => EYE_FLOOR).flat(), ...HEAD_FLOOR];
  const design = buildDesign(samples, (f) => rawFeatures(f, eyeSet), floors);
  if (!design || design.rows.length < MIN_ROWS.raw || design.folds.length < MIN_TARGETS.raw) return null;
  const { rows, Z } = design;
  const candidates: ModelCandidate[] = [];
  const PhiByKind: Partial<Record<ModelKind, number[][]>> = {};
  let bestPoly: { lambda: number; cvError: number } | null = null;

  for (const kind of ['linear', 'poly'] as ModelKind[]) {
    const Phi = Z.map((z) => expand(z, kind, eyes));
    PhiByKind[kind] = Phi;
    for (const r of ridgeCv(design, Phi, LAMBDAS, ctx.aspect)) {
      candidates.push({ kind, lambda: r.lambda, cvError: r.cvError });
      if (kind === 'poly' && (!bestPoly || r.cvError < bestPoly.cvError)) bestPoly = r;
    }
  }

  // Nonlinear residual correction on top of the best polynomial model.
  let bestRbfSigma: number | null = null;
  if (bestPoly) {
    const Phi = PhiByKind.poly!;
    const { total, byFold, d } = grams(design, Phi);
    const groupRows = new Map<string, number[]>();
    rows.forEach((r, i) => groupRows.set(r.s.group, [...(groupRows.get(r.s.group) ?? []), i]));
    const groups = [...groupRows.keys()];
    const groupMeanZ = new Map(groups.map((g) => [g, meanVec(groupRows.get(g)!.map((i) => Z[i]))]));
    const dists: number[] = [];
    for (let a = 0; a < groups.length; a++)
      for (let b = a + 1; b < groups.length; b++) dists.push(Math.sqrt(sqDist(groupMeanZ.get(groups[a])!, groupMeanZ.get(groups[b])!)));
    dists.sort((x, y) => x - y);
    const medDist = dists[dists.length >> 1] || 1;
    let bestRbf = Infinity;
    for (const factor of [0.5, 1, 2]) {
      const sigma = medDist * factor;
      let mse = 0;
      try {
        for (const f of design.folds) {
          const { wx, wy } = solveGram(total, byFold.get(f)!, bestPoly.lambda, d);
          const train = groups
            .filter((g) => rows[groupRows.get(g)![0]].s.fold !== f)
            .map((g) => {
              const idx = groupRows.get(g)!;
              const rx = idx.reduce((s, i) => s + rows[i].s.target.x - dot(Phi[i], wx), 0) / idx.length;
              const ry = idx.reduce((s, i) => s + rows[i].s.target.y - dot(Phi[i], wy), 0) / idx.length;
              return { z: groupMeanZ.get(g)!, rx, ry };
            });
          const rbf = fitRbf(train, sigma);
          const idxs = design.foldIdx.get(f)!;
          let se = 0;
          for (const i of idxs) {
            const c = rbfPredict(rbf, Z[i]);
            se += diagError({ x: dot(Phi[i], wx) + c.x, y: dot(Phi[i], wy) + c.y }, rows[i].s.target, ctx.aspect) ** 2;
          }
          mse += se / idxs.length;
        }
      } catch {
        continue;
      }
      const cvError = Math.sqrt(mse / design.folds.length);
      candidates.push({ kind: 'poly-rbf', lambda: bestPoly.lambda, cvError });
      if (cvError < bestRbf) {
        bestRbf = cvError;
        bestRbfSigma = sigma;
      }
    }
  }
  if (!candidates.length) return null;

  return {
    candidates,
    build: (c) => {
      const baseKind: ModelKind = c.kind === 'linear' ? 'linear' : 'poly';
      const Phi = PhiByKind[baseKind]!;
      const { total, d } = grams(design, Phi);
      const { wx, wy } = solveGram(total, null, c.lambda, d);
      let rbf: GazeModel['rbf'] = null;
      if (c.kind === 'poly-rbf' && bestRbfSigma) {
        const byGroup = new Map<string, number[]>();
        rows.forEach((r, i) => byGroup.set(r.s.group, [...(byGroup.get(r.s.group) ?? []), i]));
        const pts = [...byGroup.values()].map((idx) => ({
          z: meanVec(idx.map((i) => Z[i])),
          rx: idx.reduce((s, i) => s + rows[i].s.target.x - dot(Phi[i], wx), 0) / idx.length,
          ry: idx.reduce((s, i) => s + rows[i].s.target.y - dot(Phi[i], wy), 0) / idx.length,
        }));
        rbf = fitRbf(pts, bestRbfSigma);
      }
      return { eyeSet, kind: c.kind, lambda: c.lambda, mean: design.mean, std: design.std, wx, wy, rbf, geo: null, cvError: c.cvError, candidates: [] };
    },
  };
}

/**
 * Fit and select the best model for one eye set. Returns null if there is not
 * enough usable data (e.g. that eye was rarely visible).
 */
export function fitGazeModel(samples: TrainingSample[], eyeSet: EyeSet, ctx: FitContext): GazeModel | null {
  const families = ctx.families ?? ['geo', 'raw'];
  const fits: FamilyFit[] = [];
  if (families.includes('geo')) {
    const g = fitGeoFamily(samples, eyeSet, ctx);
    if (g) fits.push(g);
  }
  if (families.includes('raw')) {
    const r = fitRawFamily(samples, eyeSet, ctx);
    if (r) fits.push(r);
  }
  if (families.includes('eye')) {
    const e = fitEyeFamily(samples, eyeSet, ctx);
    if (e) fits.push(e);
  }
  // Engine B needs both eye crops: binocular models only.
  if (families.includes('app') && eyeSet === 'both') {
    const a = fitAppFamily(samples, ctx);
    if (a) fits.push(a);
  }
  const all = fits.flatMap((f) => f.candidates.map((c) => ({ c, f })));
  if (!all.length) return null;

  const best = Math.min(...all.map((a) => a.c.cvError));
  // Simplest kind within 5% of the best cross-validated error…
  const kind = MODEL_ORDER.find((k) => all.some((a) => a.c.kind === k && a.c.cvError <= best * 1.05))!;
  let ofKind = all.filter((a) => a.c.kind === kind);
  // Vertical gain: tied to the horizontal one unless an independent value is clearly
  // better (≥ 3% lower CV error) — a short head sweep cannot identify it reliably.
  const tied = ofKind.filter((a) => a.c.k === undefined || Math.abs((a.c.kv ?? a.c.k) / a.c.k - 1) < 1e-9);
  if (tied.length && Math.min(...ofKind.map((a) => a.c.cvError)) > 0.97 * Math.min(...tied.map((a) => a.c.cvError))) ofKind = tied;
  const kindBest = Math.min(...ofKind.map((a) => a.c.cvError));
  // …and within that kind, among near-equal fits (1%), the most regularised one
  // whose eye-rotation gains are closest to the anatomical prior.
  const prior = (c: ModelCandidate) => (c.k ? Math.abs(Math.log(c.k / PRIOR_GAIN)) + Math.abs(Math.log((c.kv ?? c.k) / PRIOR_GAIN)) : 0);
  const chosen = ofKind
    .filter((a) => a.c.cvError <= Math.min(kindBest * 1.01, best * 1.05))
    .sort((a, b) => prior(a.c) - prior(b.c) || b.c.lambda - a.c.lambda)[0];

  const model = chosen.f.build(chosen.c);
  // Report the best candidate per (kind, λ) — and the chosen gains for the geometric family.
  const summary = new Map<string, ModelCandidate>();
  for (const { c } of all) {
    const key = `${c.kind}:${c.lambda}${c.variant !== undefined ? `:v${c.variant}` : ''}`;
    if (!summary.has(key) || summary.get(key)!.cvError > c.cvError) summary.set(key, c);
  }
  model.candidates = [...summary.values()];
  return model;
}

function meanVec(vs: number[][]): number[] {
  const out = new Array<number>(vs[0].length).fill(0);
  for (const v of vs) v.forEach((x, i) => (out[i] += x / vs.length));
  return out;
}

function sqDist(a: number[], b: number[]) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2;
  return s;
}

export const isAppearance = (k: ModelKind) => k === 'app' || k === 'app-poly';

export function predictWithModel(model: GazeModel, f: FrameFeatures): Point2 | null {
  if (isAppearance(model.kind)) {
    const raw = appearanceFeatures(f, model.appVariant ?? 0);
    if (!raw) return null;
    const phi = appBasis(standardize(raw, model.mean, model.std), model.kind);
    const x = dot(phi, model.wx);
    const y = dot(phi, model.wy);
    return Number.isFinite(x) && Number.isFinite(y) ? { x, y } : null;
  }
  const geo = isGeo(model.kind);
  const eyeOnly = model.kind === 'eye';
  const raw = eyeOnly
    ? eyeOnlyFeatures(f, model.eyeSet)
    : geo
      ? geoFeatures(f, model.eyeSet, model.geo ?? { k: PRIOR_GAIN, kv: PRIOR_GAIN })
      : rawFeatures(f, model.eyeSet);
  if (!raw) return null;
  const z = standardize(raw, model.mean, model.std);
  const phi = geo || eyeOnly ? expandGeo(z, eyeOnly ? 'geo' : model.kind) : expand(z, model.kind === 'linear' ? 'linear' : 'poly', nEyes(model.eyeSet));
  let x = dot(phi, model.wx);
  let y = dot(phi, model.wy);
  if (model.rbf) {
    const c = rbfPredict(model.rbf, z);
    x += c.x;
    y += c.y;
  }
  return Number.isFinite(x) && Number.isFinite(y) ? { x, y } : null;
}
