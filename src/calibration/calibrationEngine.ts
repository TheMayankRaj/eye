/**
 * Calibration engine (pure logic, no React).
 *
 * - builds calibration plans:
 *     keyboard   V4 default: 5 targets on real keys + one short head-motion sweep,
 *                validated on 5 other keys (see keyboardCalibration.ts)
 *     fast       5 targets + one short head-motion sweep + 3 validation targets
 *                (V3 default, ≈ 6–8 s with good tracking); weak regions are then
 *                refined adaptively (up to the 9-point grid)
 *     quick      9 targets + yaw/pitch/translate sweeps (V2, kept for benchmarks)
 *     precision  16 targets + keyboard targets + 15 head-movement steps (V2)
 * - collects samples per target with real timestamps: waits until the eyes
 *   have landed (stability-gated settle), rejects blinks, invalid iris geometry
 *   and outliers, and finishes as soon as enough good samples exist
 * - fits the binocular + single-eye models and the legacy V1 model
 * - records the calibrated head-pose range and reference posture
 */
import { isFallbackValid, type FusionModels } from '../tracking/binocularFusion';
import type { FrameFeatures } from '../tracking/eyeFeatureExtractor';
import { aggregateSamples } from './aggregateFrames';
import { fitGazeModel, isAppearance, type GazeModel, type ModelFamily, type TrainingSample } from '../tracking/gazeRegression';
import { eyeQuality } from '../tracking/trackingConfidence';
import { fitCalibration as fitLegacy, type CalibrationModel, type Viewport } from '../utils/calibration';
import type { Point2 } from '../utils/gazeEstimator';
import { median } from '../utils/smoothing';
import { keyCenter, planKeyboardCalibration, type KeyRectN, type RegionalCorrection } from './keyboardCalibration';

export type CalibrationMode = 'keyboard' | 'fast' | 'quick' | 'precision';
export type Session = 'neutral' | 'yaw' | 'pitch' | 'translate' | 'circle';

export interface CalibrationStep {
  id: string;
  target: Point2;
  session: Session;
  purpose: 'fit' | 'validate';
  /** Minimum settle time after the target appears. */
  settleMs: number;
  /** Adaptive settle: collection starts once the eyes are steady, at the latest after this. */
  maxSettleMs?: number;
  /** Nominal collection time. */
  collectMs: number;
  /** Adaptive collection: may finish after this once enough steady samples exist. */
  minCollectMs?: number;
  /** Collection is extended up to this time if too few valid samples arrive. */
  maxMs: number;
  minSamples: number;
  /** V4 keyboard calibration: the real key this target sits on (normalised rect). */
  key?: KeyRectN;
}

export interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export const SESSION_INSTRUCTION: Record<Session, string> = {
  neutral: 'Follow the dot with your eyes.',
  yaw: 'Keep your eyes on the dot and slowly turn your head left and right.',
  pitch: 'Keep your eyes on the dot and slowly nod your head up and down.',
  translate: 'Keep your eyes on the dot and gently lean side to side, then a little closer and back.',
  circle: 'Keep your eyes on the dot and gently move your head in a small circle.',
};

// V2 timings (kept for the quick / precision plans and benchmarks).
const NEUTRAL = { settleMs: 450, collectMs: 1100, maxMs: 2800, minSamples: 14 };
const MOTION = { settleMs: 500, collectMs: 3200, maxMs: 5500, minSamples: 40 };
// V3 fast plan: adaptive settle and collection (tunable starting values).
export const FAST_NEUTRAL = { settleMs: 200, maxSettleMs: 650, collectMs: 550, minCollectMs: 400, maxMs: 2200, minSamples: 10 };
// V5 keyboard plan (spec §6): settle 250–350 ms (adaptive: starts as soon as the
// eyes are steady), collect 400–700 ms of stable samples; blinks/unstable samples are rejected.
/**
 * Per keyboard target: settle 250–350 ms (until the eyes have landed), then collect
 * 600 ms (≥ 400 ms, ≥ 10 clean frames). Shorter collection (500 ms) was measured to
 * cost accuracy (synthetic benchmark: 41 → 40 of 43 keys, suggestions 12 → 10 of 12),
 * so it was not adopted. A target that never steadies is retried after 1.6 s.
 */
export const KEYBOARD_NEUTRAL = { settleMs: 250, maxSettleMs: 350, collectMs: 600, minCollectMs: 400, maxMs: 1600, minSamples: 10 };
export const FAST_MOTION = { settleMs: 250, collectMs: 1600, minCollectMs: 900, maxMs: 3600, minSamples: 22 };

export const targetKey = (p: Point2) => `${p.x.toFixed(3)},${p.y.toFixed(3)}`;

function step(target: Point2, session: Session, purpose: 'fit' | 'validate', i: number, timing?: Partial<CalibrationStep>): CalibrationStep {
  return { id: `${purpose}-${session}-${i}`, target, session, purpose, ...(session === 'neutral' ? NEUTRAL : MOTION), ...timing };
}

/** Keyboard-region targets (normalised), derived from the on-screen keyboard rectangle. */
export function keyboardTargets(kb: Rect | null): Point2[] {
  if (!kb || kb.w <= 0 || kb.h <= 0) return [];
  const at = (fx: number, fy: number) => ({ x: kb.x + kb.w * fx, y: kb.y + kb.h * fy });
  return [at(0.12, 0.2), at(0.88, 0.2), at(0.5, 0.45), at(0.12, 0.82), at(0.88, 0.82)];
}

/** The fast plan's 5 targets: centre and four corners (ordered for a short path). */
export const FAST_TARGETS: Point2[] = [
  { x: 0.5, y: 0.5 },
  { x: 0.1, y: 0.12 },
  { x: 0.9, y: 0.12 },
  { x: 0.9, y: 0.88 },
  { x: 0.1, y: 0.88 },
];
export const FAST_VALIDATION: Point2[] = [
  { x: 0.32, y: 0.36 },
  { x: 0.68, y: 0.36 },
  { x: 0.5, y: 0.76 },
];
/** Extra targets used to refine weak regions (together with FAST_TARGETS they form the 9-point grid). */
export const REFINE_POOL: Point2[] = [
  { x: 0.5, y: 0.1 },
  { x: 0.9, y: 0.5 },
  { x: 0.5, y: 0.9 },
  { x: 0.1, y: 0.5 },
];

export function buildPlan(mode: CalibrationMode, keyboard: Rect | null, keys: KeyRectN[] = []): { fit: CalibrationStep[]; validate: CalibrationStep[] } {
  const fit: CalibrationStep[] = [];
  const validate: CalibrationStep[] = [];
  const kbPlan = mode === 'keyboard' ? planKeyboardCalibration(keys) : null;
  if (kbPlan) {
    kbPlan.fit.forEach((f) => fit.push({ ...step(f.target, 'neutral', 'fit', fit.length, KEYBOARD_NEUTRAL), ...(f.key ? { key: f.key } : {}) }));
    fit.push(step(kbPlan.motion, 'circle', 'fit', fit.length, FAST_MOTION));
    kbPlan.validate.forEach((k, i) => validate.push({ ...step(keyCenter(k), 'neutral', 'validate', i, KEYBOARD_NEUTRAL), key: k }));
  } else if (mode === 'fast' || mode === 'keyboard') {
    FAST_TARGETS.forEach((p) => fit.push(step(p, 'neutral', 'fit', fit.length, FAST_NEUTRAL)));
    // One short head-motion sweep lets cross-validation personalise the eye-rotation gain.
    fit.push(step({ x: 0.5, y: 0.5 }, 'circle', 'fit', fit.length, FAST_MOTION));
    FAST_VALIDATION.forEach((p, i) => validate.push(step(p, 'neutral', 'validate', i, FAST_NEUTRAL)));
  } else if (mode === 'quick') {
    const xs = [0.08, 0.5, 0.92];
    const ys = [0.1, 0.5, 0.9];
    ys.forEach((y) => xs.forEach((x) => fit.push(step({ x, y }, 'neutral', 'fit', fit.length))));
    fit.push(step({ x: 0.5, y: 0.5 }, 'yaw', 'fit', fit.length));
    fit.push(step({ x: 0.5, y: 0.5 }, 'pitch', 'fit', fit.length));
    fit.push(step({ x: 0.5, y: 0.5 }, 'translate', 'fit', fit.length));
    [{ x: 0.3, y: 0.3 }, { x: 0.7, y: 0.3 }, { x: 0.7, y: 0.7 }, { x: 0.3, y: 0.7 }].forEach((p, i) =>
      validate.push(step(p, 'neutral', 'validate', i)),
    );
    validate.push(step({ x: 0.5, y: 0.62 }, 'yaw', 'validate', 4));
  } else {
    const xs = [0.06, 0.35, 0.65, 0.94];
    const ys = [0.08, 0.36, 0.64, 0.92];
    ys.forEach((y) => xs.forEach((x) => fit.push(step({ x, y }, 'neutral', 'fit', fit.length))));
    keyboardTargets(keyboard).forEach((p) => fit.push(step(p, 'neutral', 'fit', fit.length)));
    const motionTargets: Point2[] = [
      { x: 0.5, y: 0.5 },
      { x: 0.2, y: 0.2 },
      { x: 0.8, y: 0.2 },
      { x: 0.2, y: 0.78 },
      { x: 0.8, y: 0.78 },
    ];
    for (const session of ['yaw', 'pitch', 'translate'] as Session[]) {
      motionTargets.forEach((p) => fit.push(step(p, session, 'fit', fit.length)));
    }
    [
      { x: 0.25, y: 0.25 },
      { x: 0.75, y: 0.25 },
      { x: 0.5, y: 0.5 },
      { x: 0.25, y: 0.75 },
      { x: 0.75, y: 0.75 },
      { x: 0.5, y: 0.86 },
    ].forEach((p, i) => validate.push(step(p, 'neutral', 'validate', i)));
    validate.push(step({ x: 0.5, y: 0.6 }, 'yaw', 'validate', 6));
    validate.push(step({ x: 0.35, y: 0.7 }, 'translate', 'validate', 7));
  }
  return { fit, validate };
}

/**
 * Adaptive refinement: extra fit targets only near the validation targets that
 * failed (two nearest per weak target from the 9-point grid complement, plus
 * keyboard-region targets if available). Returns [] if nothing useful is left.
 */
export function refinementSteps(weak: Point2[], already: Point2[], keyboard: Rect | null = null): CalibrationStep[] {
  const used = new Set(already.map(targetKey));
  const pool = [...REFINE_POOL, ...keyboardTargets(keyboard).slice(0, 3)].filter((p) => !used.has(targetKey(p)));
  const chosen = new Map<string, Point2>();
  for (const w of weak) {
    pool
      .map((p) => ({ p, d: Math.hypot(p.x - w.x, p.y - w.y) }))
      .sort((a, b) => a.d - b.d)
      .slice(0, 2)
      .forEach(({ p }) => chosen.set(targetKey(p), p));
  }
  return [...chosen.values()].map((p, i) => step(p, 'neutral', 'fit', 100 + i, FAST_NEUTRAL));
}

export interface Baselines {
  left: number | null;
  right: number | null;
}

/** Is this frame usable as a calibration sample? */
export function frameUsable(f: FrameFeatures | null, baselines: Baselines): { ok: boolean; reason?: string } {
  if (!f) return { ok: false, reason: 'face' };
  const ql = eyeQuality(f.left, baselines.left, f.blink?.left ?? NaN);
  const qr = eyeQuality(f.right, baselines.right, f.blink?.right ?? NaN);
  if ((ql.closed && qr.closed) || (ql.closed && !f.right) || (qr.closed && !f.left)) return { ok: false, reason: 'blink' };
  // Partly closed eyes (start/end of a blink) distort the iris position: reject them too.
  // Only judged against a personal baseline (a population default would reject narrow eyes).
  const lidOk = (q: typeof ql, present: boolean, base: number | null) => !present || base === null || q.openRatio >= 0.72;
  if (!lidOk(ql, !!f.left, baselines.left) || !lidOk(qr, !!f.right, baselines.right)) return { ok: false, reason: 'blink' };
  const blinkish = Math.max(f.blink?.left ?? 0, f.blink?.right ?? 0);
  if (Number.isFinite(blinkish) && blinkish > 0.45) return { ok: false, reason: 'blink' };
  if (ql.confidence < 0.3 && qr.confidence < 0.3) return { ok: false, reason: 'quality' };
  return { ok: true };
}

const madFilter = (frames: FrameFeatures[], pick: (f: FrameFeatures) => number | null) => {
  const vals = frames.map(pick);
  const valid = vals.filter((v): v is number => v !== null);
  if (valid.length < 3) return frames.map(() => true);
  const med = median(valid);
  const mad = median(valid.map((v) => Math.abs(v - med)));
  const limit = Math.max(3 * 1.4826 * mad, 0.005);
  return vals.map((v) => v === null || Math.abs(v - med) <= limit);
};

const EYE_SERIES: Array<(f: FrameFeatures) => number | null> = [
  (f) => f.left?.h ?? null,
  (f) => f.left?.v ?? null,
  (f) => f.right?.h ?? null,
  (f) => f.right?.v ?? null,
];

/** Neutral fixation: remove samples far from the per-target median (MAD-based). */
export function filterNeutral(frames: FrameFeatures[]): FrameFeatures[] {
  const keeps = EYE_SERIES.map((pick) => madFilter(frames, pick));
  return frames.filter((_, i) => keeps.every((k) => k[i]));
}

/**
 * Head-movement sessions: eye features legitimately change over time, so
 * outliers are detected as spikes against a 5-sample running median.
 */
export function filterMotion(frames: FrameFeatures[]): FrameFeatures[] {
  if (frames.length < 7) return frames;
  const keep = frames.map(() => true);
  for (const pick of EYE_SERIES) {
    const vals = frames.map(pick);
    const resid = vals.map((v, i) => {
      if (v === null) return null;
      const win = vals.slice(Math.max(0, i - 2), i + 3).filter((x): x is number => x !== null);
      return v - median(win);
    });
    const absRes = resid.filter((r): r is number => r !== null).map(Math.abs);
    const limit = Math.max(4 * 1.4826 * median(absRes), 0.012);
    resid.forEach((r, i) => {
      if (r !== null && Math.abs(r) > limit) keep[i] = false;
    });
  }
  return frames.filter((_, i) => keep[i]);
}

/** Mean iris position of the available eyes (for the landing / stability test). */
function eyePos(f: FrameFeatures): Point2 | null {
  const es = [f.left, f.right].filter((e): e is NonNullable<typeof e> => !!e);
  if (!es.length) return null;
  return { x: es.reduce((s, e) => s + e.h, 0) / es.length, y: es.reduce((s, e) => s + e.v, 0) / es.length };
}

/** Eyes are considered landed when the last 4 usable frames span less than this (eye widths). */
export const LANDED_SPAN = 0.025;

export type CollectorPhase = 'settle' | 'collect' | 'done' | 'retry';

export interface CollectorUpdate {
  phase: CollectorPhase;
  progress: number;
  warning: string | null;
}

/** Collects samples for one calibration step using real timestamps. */
export class StepCollector {
  private t0: number | null = null;
  private collectStart: number | null = null;
  private recent: Point2[] = [];
  private frames: FrameFeatures[] = [];
  private poseMin = [Infinity, Infinity, Infinity];
  private poseMax = [-Infinity, -Infinity, -Infinity];
  result: FrameFeatures[] = [];
  /** Time from the step's first frame to completion (ms). */
  elapsedMs = 0;

  constructor(public step: CalibrationStep) {}

  /** Head-movement range achieved so far: yaw/pitch in degrees, translation in cm. */
  motionRange() {
    return this.poseMax.map((v, i) => (Number.isFinite(v) ? v - this.poseMin[i] : 0));
  }

  private landed(f: FrameFeatures | null, usable: boolean): boolean {
    const p = f && usable ? eyePos(f) : null;
    if (!p) return false;
    this.recent.push(p);
    if (this.recent.length > 4) this.recent.shift();
    if (this.recent.length < 4) return false;
    const xs = this.recent.map((q) => q.x);
    const ys = this.recent.map((q) => q.y);
    return Math.max(...xs) - Math.min(...xs) < LANDED_SPAN && Math.max(...ys) - Math.min(...ys) < LANDED_SPAN;
  }

  push(f: FrameFeatures | null, t: number, baselines: Baselines): CollectorUpdate {
    this.t0 ??= t;
    const s = this.step;
    const elapsed = t - this.t0;
    this.elapsedMs = elapsed;
    const usable = frameUsable(f, baselines);
    let warning: string | null = null;
    if (!usable.ok) {
      warning =
        usable.reason === 'face'
          ? 'Face not detected — keep your face in view of the camera.'
          : usable.reason === 'blink'
            ? null
            : 'Eyes not clearly visible — improve lighting or reduce glare.';
    }

    // ---- Settle: fixed minimum, then (adaptive) wait until the eyes have landed.
    if (this.collectStart === null) {
      const adaptive = s.maxSettleMs !== undefined && s.session === 'neutral';
      const landed = this.landed(f, usable.ok);
      const ready = elapsed >= s.settleMs && (!adaptive || landed || elapsed >= s.maxSettleMs!);
      if (!ready) return { phase: 'settle', progress: 0, warning };
      this.collectStart = t;
    }
    const collected = t - this.collectStart;

    if (usable.ok && f) {
      this.frames.push(f);
      const p = f.pose;
      const v = [p.yaw * 57.3, p.pitch * 57.3, Math.abs(p.tz) > 2 ? p.tx : 0];
      v.forEach((x, i) => {
        this.poseMin[i] = Math.min(this.poseMin[i], x);
        this.poseMax[i] = Math.max(this.poseMax[i], x);
      });
    }

    const minCollect = s.minCollectMs ?? s.collectMs;
    const progress = Math.min(collected / minCollect, 1);
    if (collected < minCollect) return { phase: 'collect', progress, warning };

    const filtered = s.session === 'neutral' ? filterNeutral(this.frames) : filterMotion(this.frames);
    const [yawR, pitchR, txR] = this.motionRange();
    const motionOk =
      s.session === 'neutral' ||
      (s.session === 'yaw' && yawR >= 8) ||
      (s.session === 'pitch' && pitchR >= 6) ||
      (s.session === 'translate' && txR >= 2) ||
      (s.session === 'circle' && yawR >= 6 && pitchR >= 4);
    const enough = filtered.length >= s.minSamples && filtered.length >= this.frames.length * 0.6;
    const nominalDone = collected >= s.collectMs;
    const adaptiveDone = s.minCollectMs !== undefined;

    if (enough && (motionOk || elapsed >= s.maxMs) && (adaptiveDone || nominalDone)) {
      this.result = filtered;
      return { phase: 'done', progress: 1, warning: null };
    }
    if (elapsed >= s.maxMs) {
      // A motion sweep that collected steady samples but too little movement is still useful.
      if (enough) {
        this.result = filtered;
        return { phase: 'done', progress: 1, warning: null };
      }
      return { phase: 'retry', progress: 1, warning: 'Not enough steady samples — retrying this target.' };
    }
    if (!motionOk && enough) {
      warning =
        s.session === 'yaw'
          ? 'Turn your head a little further left and right.'
          : s.session === 'pitch'
            ? 'Nod a little further up and down.'
            : s.session === 'circle'
              ? 'Move your head a little more — keep your eyes on the dot.'
              : 'Lean a little further side to side.';
    } else if (!enough && !warning) warning = 'Hold your gaze on the dot…';
    return { phase: 'collect', progress, warning };
  }
}

export interface PoseRange {
  min: number[];
  max: number[];
}

export interface GazeCalibration {
  mode: CalibrationMode;
  models: FusionModels;
  legacy: CalibrationModel | null;
  baselines: { left: number | null; right: number | null };
  poseRange: PoseRange;
  /** Median head pose during calibration [yaw, pitch, roll (rad), tx, ty, tz (cm)]. */
  poseRef: number[];
  poseSource: 'matrix' | 'landmarks';
  viewport: Viewport;
  /** Quick-correction offset in normalised screen units. */
  offset: Point2;
  /** Quick-correction scale about the screen centre (1 = none). */
  scale: Point2;
  sampleCount: number;
  /** Distinct fit targets used. */
  targetCount: number;
  /** Measured wall-clock calibration time (ms), if recorded by the UI. */
  durationMs: number | null;
  createdAt: number;
  /**
   * V4: residual correction over the keyboard (part of the model, applied before
   * the quick correction). Only present when it improved leave-one-key-out error.
   */
  regional?: RegionalCorrection | null;
  /**
   * V5 engine comparison on this calibration: best held-out (leave-one-target-out)
   * error of the landmark models (engine A) and the appearance model (engine B),
   * in px, and which one the binocular model uses. Engine B is null when it did not run.
   */
  engines?: {
    landmarkPx: number | null;
    appearancePx: number | null;
    chosen: 'landmark' | 'appearance';
    appearanceVariant: number | null;
    /**
     * Median error on the validation keys (never used for fitting), per engine, in px.
     * When present, the engine was chosen on these keys rather than on the
     * leave-one-target-out error (which, with ~5 corner targets, measures
     * extrapolation and greatly overstates the error on the keys).
     */
    validationPx?: { landmark: number | null; appearance: number | null; keys: number };
  };
  /** The best model of each engine, so the engine can be chosen on independent validation keys. */
  alternatives?: {
    landmark: GazeModel | null;
    appearance: GazeModel | null;
  };
}

export interface CollectedSample {
  features: FrameFeatures;
  step: CalibrationStep;
}

export const poseVector = (f: FrameFeatures) => [f.pose.yaw, f.pose.pitch, f.pose.roll, f.pose.tx, f.pose.ty, f.pose.tz];
/** Margins added to the calibrated head-pose range: rad, rad, rad, cm, cm, cm. */
const POSE_MARGIN = [0.12, 0.1, 0.12, 4, 4, 8];
/** The geometric model extrapolates translation physically, so it gets a wider (still bounded) range. */
const GEO_POSE_MARGIN = [0.14, 0.12, 0.15, 6, 5, 10];

function percentile(sorted: number[], q: number) {
  return sorted[Math.min(sorted.length - 1, Math.max(0, Math.round(q * (sorted.length - 1))))];
}

export const MIN_CALIBRATION_TARGETS = 4;

/**
 * Keyboard calibration fits robust aggregates instead of raw frames (see
 * aggregateFrames.ts): one component-wise-median row per fixation target and one
 * per 4 consecutive frames of the head-movement sweep. Measured on 6 simulated
 * subjects × 5 seeds, all 43 keys and cards, same calibration time: keys hit
 * 970 → 1001 / 1290; the two noisy subjects 134 → 168 / 430. (Choosing between
 * the aggregate and the per-frame fit on the 5 validation keys measured no
 * better — 1000 / 1290 — so it is not done.)
 * Per-frame fitting was the cause of a systematic key error that longer
 * collection alone could not remove. Mutable for benchmarks.
 */
export const FIT_OPTIONS = { aggregate: true, neutralChunk: 1000, chunk: 4, minRowsGeo: 6 };

export function fitGazeCalibration(
  samples: CollectedSample[],
  mode: CalibrationMode,
  viewport: Viewport,
  /** Restrict model families ('raw' reproduces the V2 feature models, for benchmarks). */
  families?: ModelFamily[],
): GazeCalibration {
  const neutralTargets = new Set(samples.filter((s) => s.step.session === 'neutral').map((s) => targetKey(s.step.target)));
  if (neutralTargets.size < MIN_CALIBRATION_TARGETS) throw new Error('Too few calibration targets were captured.');

  const groupKey = (s: CollectedSample) => `${targetKey(s.step.target)}:${s.step.session}`;
  const aggregate = FIT_OPTIONS.aggregate && mode === 'keyboard';
  const fitSamples = aggregate
    ? [
        ...aggregateSamples(
          samples.filter((s) => s.step.session === 'neutral'),
          groupKey,
          FIT_OPTIONS.neutralChunk,
        ),
        ...aggregateSamples(
          samples.filter((s) => s.step.session !== 'neutral'),
          groupKey,
          FIT_OPTIONS.chunk,
        ),
      ]
    : samples;
  const training: TrainingSample[] = fitSamples.map((s) => ({
    features: s.features,
    target: s.step.target,
    fold: targetKey(s.step.target),
    group: `${targetKey(s.step.target)}:${s.step.session}`,
  }));
  // Keyboard (V4) calibration also fits an eye-only candidate, so head compensation
  // is switched off when cross-validation shows it does not help (spec §7).
  // V5: the appearance family is a candidate whenever engine B produced features.
  const ctx = { aspect: viewport.width / Math.max(viewport.height, 1), minRowsGeo: aggregate ? FIT_OPTIONS.minRowsGeo : undefined, families: families ?? (mode === 'keyboard' ? (['geo', 'raw', 'eye', 'app'] as ModelFamily[]) : (['geo', 'raw', 'app'] as ModelFamily[])) };
  const both = fitGazeModel(training, 'both', ctx);
  const usesApp = !!both && isAppearance(both.kind);
  const landmarkOnly = usesApp ? fitGazeModel(training, 'both', { ...ctx, families: ctx.families.filter((f) => f !== 'app') }) : both;
  const bothFallback = usesApp ? landmarkOnly : null;
  // Best appearance-only model too (when engine B produced features), so the engine
  // can be re-chosen on the validation keys.
  const hasApp = ctx.families.includes('app') && training.some((t) => t.features.appearance);
  const appearanceOnly = usesApp ? both : hasApp ? fitGazeModel(training, 'both', { ...ctx, families: ['app'] }) : null;
  const diagPx = Math.hypot(viewport.width, viewport.height);
  const bestPx = (pred: (c: { kind: string }) => boolean) => {
    const v = (both?.candidates ?? []).filter((c) => pred(c)).map((c) => c.cvError);
    return v.length ? Math.min(...v) * diagPx : null;
  };
  const engines = {
    landmarkPx: bestPx((c) => !isAppearance(c.kind as never)),
    appearancePx: bestPx((c) => isAppearance(c.kind as never)),
    chosen: (usesApp ? 'appearance' : 'landmark') as 'landmark' | 'appearance',
    appearanceVariant: usesApp ? (both!.appVariant ?? null) : null,
  };
  const left = fitGazeModel(training, 'left', ctx);
  const right = fitGazeModel(training, 'right', ctx);
  if (!both && !left && !right) throw new Error('The gaze model could not be fitted. Make sure both eyes are visible and well lit.');

  let legacy: CalibrationModel | null = null;
  try {
    const legacySamples = samples
      .filter((s) => s.step.session === 'neutral' && s.features.legacy)
      .map((s) => ({ features: s.features.legacy!, target: s.step.target }));
    legacy = fitLegacy(legacySamples, { viewport });
  } catch {
    legacy = null;
  }

  const neutral = samples.filter((s) => s.step.session === 'neutral').map((s) => s.features);
  const opens = (pick: (f: FrameFeatures) => number | undefined) => {
    const v = neutral.map(pick).filter((x): x is number => x !== undefined);
    return v.length ? median(v) : null;
  };

  const geoModel = (both ?? left ?? right)!.geo !== null;
  const margins = geoModel ? GEO_POSE_MARGIN : POSE_MARGIN;
  const vecs = samples.map((s) => poseVector(s.features));
  const min: number[] = [];
  const max: number[] = [];
  for (let i = 0; i < 6; i++) {
    const col = vecs.map((v) => v[i]).sort((a, b) => a - b);
    const lo = percentile(col, 0.03);
    const hi = percentile(col, 0.97);
    const margin = Math.max(margins[i], (hi - lo) * 0.25);
    min.push(lo - margin);
    max.push(hi + margin);
  }
  const nvecs = neutral.map(poseVector);
  const poseRef = [0, 1, 2, 3, 4, 5].map((i) => median(nvecs.map((v) => v[i])));

  return {
    mode,
    models: {
      both,
      left,
      right,
      leftValidated: isFallbackValid(left, both),
      rightValidated: isFallbackValid(right, both),
      bothFallback,
    },
    engines,
    alternatives: {
      landmark: landmarkOnly ?? null,
      appearance: appearanceOnly ?? null,
    },
    legacy,
    baselines: { left: opens((f) => f.left?.openness), right: opens((f) => f.right?.openness) },
    poseRange: { min, max },
    poseRef,
    poseSource: samples[0]?.features.pose.source ?? 'landmarks',
    viewport,
    offset: { x: 0, y: 0 },
    scale: { x: 1, y: 1 },
    sampleCount: samples.length,
    targetCount: neutralTargets.size,
    durationMs: null,
    createdAt: Date.now(),
  };
}

/** Apply the quick-correction (scale about the centre, then offset) to a model prediction. */
export function applyCorrection(cal: Pick<GazeCalibration, 'offset' | 'scale'>, p: Point2): Point2 {
  const s = cal.scale ?? { x: 1, y: 1 };
  return { x: 0.5 + s.x * (p.x - 0.5) + cal.offset.x, y: 0.5 + s.y * (p.y - 0.5) + cal.offset.y };
}

const POSE_NAMES = ['head turn (yaw)', 'head tilt up/down (pitch)', 'head roll', 'sideways position', 'vertical position', 'distance to camera'];

/** Returns a description of the first pose dimension outside the calibrated range, or null. */
export function poseOutOfRange(cal: GazeCalibration, f: FrameFeatures): string | null {
  if (f.pose.source !== cal.poseSource) return null;
  const v = poseVector(f);
  for (let i = 0; i < 6; i++) {
    if (v[i] < cal.poseRange.min[i] || v[i] > cal.poseRange.max[i]) return POSE_NAMES[i];
  }
  return null;
}
