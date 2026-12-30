/**
 * CalibrationRunner — the complete calibration flow as a framework-free state
 * machine, driven one camera frame at a time. The React overlay and the
 * synthetic benchmark both use it, so what is tested is what runs.
 *
 *   calibrate ─▶ fitting ─▶ validate ─┬─▶ done
 *                                     └─▶ refine (weak regions only) ─▶ fitting ─▶ validate (weak targets) ─▶ done
 *
 * Success is decided by measured error on independent validation targets —
 * never by a timer running out. In keyboard mode (V4) the targets are real keys
 * and a validation key passes only if the gaze lands inside it.
 */
import { fuseGaze } from '../tracking/binocularFusion';
import type { FrameFeatures } from '../tracking/eyeFeatureExtractor';
import { eyeQuality } from '../tracking/trackingConfidence';
import type { Viewport } from '../utils/calibration';
import type { Point2 } from '../utils/gazeEstimator';
import {
  applyCorrection,
  buildPlan,
  fitGazeCalibration,
  refinementSteps,
  StepCollector,
  targetKey,
  type Baselines,
  type CalibrationMode,
  type CalibrationStep,
  type CollectedSample,
  type GazeCalibration,
  type Rect,
} from './calibrationEngine';
import { buildQualityReport, type KeySize, type QualityReport, type ValidationRecord } from './calibrationValidator';
import { applyRegional, chooseRegional, keyboardVerdict, refinementKeys, validateKey, type KeyboardVerdict, type KeyRectN, type RegionalResult } from './keyboardCalibration';
import { keyCenter } from './keyboardCalibration';

export type RunnerPhase = 'calibrate' | 'fitting' | 'validate' | 'done' | 'failed';

export interface RunnerOptions {
  mode: CalibrationMode;
  keyboard: Rect | null;
  viewport: Viewport;
  keySize: KeySize;
  /** Personal eye-openness baselines measured before calibration (optional). */
  baselines?: Baselines;
  /** Real key rectangles (normalised) for keyboard calibration. */
  keys?: KeyRectN[];
  /** Automatic refinement rounds after a failed validation (fast 1, keyboard 2). */
  refineRounds?: number;
  maxRetries?: number;
}

export interface RunnerUpdate {
  phase: RunnerPhase;
  step: CalibrationStep | null;
  index: number;
  total: number;
  progress: number;
  warning: string | null;
  /** True when the current step changed on this frame. */
  stepChanged: boolean;
}

export interface RunnerResult {
  calibration: GazeCalibration;
  report: QualityReport;
  /** Measured duration from the first calibration frame to the end of validation (ms). */
  durationMs: number;
  refined: boolean;
  validationPassed: boolean;
  /** Keyboard mode: per-key validation (held-out) and the regional-correction decision. */
  keyboard?: { verdict: KeyboardVerdict; regional: Omit<RegionalResult, 'heldOut' | 'correction'>; fitTargets: number; headCompensation: boolean };
}

/** Is the measured accuracy good enough to skip refinement? */
export function validationPasses(report: QualityReport, vp: Viewport, key: KeySize): { pass: boolean; weak: Point2[] } {
  const diag = Math.hypot(vp.width, vp.height);
  const meanLimit = Math.max(0.55 * key.w, 0.035 * diag);
  const targetLimit = Math.max(0.9 * key.w, 0.05 * diag);
  const neutral = report.perTarget.filter((t) => t.session === 'neutral');
  const weak = neutral.filter((t) => t.problem || t.meanErrorPx > targetLimit).map((t) => t.target);
  const missing = report.samples === 0;
  return { pass: !missing && report.meanErrorPx <= meanLimit && weak.length === 0, weak: missing ? [] : weak };
}

export function predictCalibrated(cal: GazeCalibration, f: FrameFeatures): Point2 | null {
  const ql = eyeQuality(f.left, cal.baselines.left, f.blink?.left ?? NaN);
  const qr = eyeQuality(f.right, cal.baselines.right, f.blink?.right ?? NaN);
  const r = fuseGaze(cal.models, f, ql.confidence, qr.confidence);
  return r.point ? applyCorrection(cal, applyRegional(cal.regional, r.point)) : null;
}

export interface RecordedStep {
  step: { id: string; purpose: string; session: string; target: Point2; key: KeyRectN | null };
  frames: FrameFeatures[];
}

export interface CalibrationRecording {
  format: 'eyechat-calibration-recording';
  version: 1;
  createdAt: string;
  mode: CalibrationMode;
  viewport: Viewport;
  keySize: KeySize;
  keys: KeyRectN[];
  fit: RecordedStep[];
  validation: RecordedStep[];
  result: unknown;
  [extra: string]: unknown;
}

/** B must beat A by this margin on the validation keys (it costs a second network per frame). */
export const ENGINE_B_MARGIN = 0.9;

/**
 * Engine choice on the validation keys: median distance (px) between the median
 * prediction on each key and the key centre, for engine A (landmarks) and engine B
 * (appearance). Mutates `cal` to use the better engine. No-op unless both engines
 * have a model and the records carry their frames.
 */
export function chooseEngineOnKeys(cal: GazeCalibration, records: ValidationRecord[], vp: Viewport) {
  const alt = cal.alternatives;
  const keyed = records.filter((r) => r.step.key && r.step.session === 'neutral' && r.frames?.length);
  if (!alt?.landmark || !keyed.length) return;
  const score = (models: GazeCalibration['models']) => {
    const c = { ...cal, models, regional: null };
    const errs = keyed
      .map((r) => validateKey(r.step.key!, r.frames!.map((ff) => predictCalibrated(c, ff)).filter((p): p is Point2 => p !== null), vp))
      .filter((v): v is NonNullable<typeof v> => v !== null)
      .map((v) => Math.hypot(v.dxPx, v.dyPx))
      .sort((a, b) => a - b);
    return errs.length >= Math.min(3, keyed.length) ? errs.reduce((a, b) => a + b, 0) / errs.length : null;
  };
  const landmarkModels = { ...cal.models, both: alt.landmark, bothFallback: null };
  const a = score(landmarkModels);
  const appModels = alt.appearance ? { ...cal.models, both: alt.appearance, bothFallback: alt.landmark } : null;
  const b = appModels ? score(appModels) : null;
  const useB = appModels !== null && b !== null && (a === null || b < a * ENGINE_B_MARGIN);
  cal.models = useB ? appModels! : landmarkModels;
  cal.engines = {
    landmarkPx: cal.engines?.landmarkPx ?? null,
    appearancePx: cal.engines?.appearancePx ?? null,
    chosen: useB ? 'appearance' : 'landmark',
    appearanceVariant: useB ? (alt.appearance!.appVariant ?? null) : null,
    validationPx: { landmark: a, appearance: b, keys: keyed.length },
  };
}

export class CalibrationRunner {
  readonly opts: Required<Omit<RunnerOptions, 'baselines' | 'keys'>> & { baselines: Baselines; keys: KeyRectN[] };
  phase: RunnerPhase = 'calibrate';
  queue: CalibrationStep[];
  index = 0;
  result: RunnerResult | null = null;
  failure: string | null = null;
  samples: CollectedSample[] = [];
  records: ValidationRecord[] = [];
  calibration: GazeCalibration | null = null;

  private plan: ReturnType<typeof buildPlan>;
  private collector: StepCollector;
  private retries = 0;
  private t0: number | null = null;
  private lastT = 0;
  private refinesLeft: number;
  private refined = false;
  private opensL: number[] = [];
  private opensR: number[] = [];

  constructor(opts: RunnerOptions) {
    this.opts = {
      // One refinement round: a second one cost ~6 s on a real webcam (22.8 s total,
      // 13 targets) without fixing the weak keys, whose error was larger than the keys.
      refineRounds: opts.mode === 'fast' || opts.mode === 'keyboard' ? 1 : 0,
      maxRetries: 2,
      ...opts,
      keys: opts.keys ?? [],
      baselines: opts.baselines ?? { left: null, right: null },
    };
    this.plan = buildPlan(opts.mode, opts.keyboard, this.opts.keys);
    this.keyMode = this.plan.validate.some((s) => s.key);
    this.queue = this.plan.fit;
    this.collector = new StepCollector(this.queue[0]);
    this.refinesLeft = this.opts.refineRounds;
  }

  get step(): CalibrationStep | null {
    return this.phase === 'calibrate' || this.phase === 'validate' ? (this.queue[this.index] ?? null) : null;
  }

  /** Steps planned so far (grows if refinement is needed). */
  get plannedSteps() {
    return this.plan.fit.length + this.plan.validate.length;
  }

  private baselines(): Baselines {
    const med = (v: number[]) => [...v].sort((a, b) => a - b)[v.length >> 1];
    return {
      left: this.opts.baselines.left ?? (this.opensL.length > 20 ? med(this.opensL) : null),
      right: this.opts.baselines.right ?? (this.opensR.length > 20 ? med(this.opensR) : null),
    };
  }

  private update(progress: number, warning: string | null, stepChanged: boolean): RunnerUpdate {
    return { phase: this.phase, step: this.step, index: this.index, total: this.queue.length, progress, warning, stepChanged };
  }

  private startQueue(phase: 'calibrate' | 'validate', queue: CalibrationStep[]) {
    this.phase = phase;
    this.queue = queue;
    this.index = 0;
    this.retries = 0;
    this.collector = new StepCollector(queue[0]);
  }

  private fail(reason: string) {
    this.phase = 'failed';
    this.failure = reason;
  }

  /** Feed one camera frame. */
  push(f: FrameFeatures | null, t: number): RunnerUpdate {
    if (this.phase !== 'calibrate' && this.phase !== 'validate') return this.update(0, null, false);
    this.t0 ??= t;
    this.lastT = t;
    const upd = this.collector.push(f, t, this.baselines());

    if (upd.phase === 'retry') {
      this.retries++;
      if (this.retries > this.opts.maxRetries) return this.advance(); // skipped; fitting checks enough remain
      this.collector = new StepCollector(this.queue[this.index]);
      return this.update(0, upd.warning, false);
    }
    if (upd.phase !== 'done') return this.update(upd.progress, upd.warning, false);

    const step = this.queue[this.index];
    const frames = this.collector.result;
    if (this.phase === 'calibrate') {
      for (const ff of frames) {
        this.samples.push({ features: ff, step });
        if (step.session === 'neutral') {
          if (ff.left) this.opensL.push(ff.left.openness);
          if (ff.right) this.opensR.push(ff.right.openness);
        }
      }
    } else if (this.calibration) {
      const cal = this.calibration;
      const predictions = frames.map((ff) => predictCalibrated(cal, ff)).filter((p): p is Point2 => p !== null);
      // Replace an earlier record of the same target (re-validation after refinement).
      this.records = this.records.filter((r) => targetKey(r.step.target) !== targetKey(step.target) || r.step.session !== step.session);
      this.records.push({ step, predictions, frames });
    }
    return this.advance();
  }

  private advance(): RunnerUpdate {
    this.retries = 0;
    if (this.index + 1 < this.queue.length) {
      this.index++;
      this.collector = new StepCollector(this.queue[this.index]);
      return this.update(0, null, true);
    }
    if (this.phase === 'calibrate') {
      this.phase = 'fitting';
      return this.update(1, null, true);
    }
    this.finishValidation();
    return this.update(1, null, true);
  }

  /**
   * The recorded session for offline benchmarking (`npm run replay`): derived
   * per-frame features (iris/eyelid positions, head pose, engine-B ray) for every
   * fit and validation target, plus the key rectangles. No images, no face mesh.
   */
  exportSession(extra: Record<string, unknown> = {}): CalibrationRecording {
    const byStep = new Map<string, { step: CalibrationStep; frames: FrameFeatures[] }>();
    for (const s of this.samples) {
      const k = `${s.step.id}`;
      const e = byStep.get(k) ?? { step: s.step, frames: [] };
      e.frames.push(s.features);
      byStep.set(k, e);
    }
    const strip = (st: CalibrationStep) => ({ id: st.id, purpose: st.purpose, session: st.session, target: st.target, key: st.key ?? null });
    return {
      format: 'eyechat-calibration-recording',
      version: 1,
      createdAt: new Date().toISOString(),
      mode: this.opts.mode,
      viewport: this.opts.viewport,
      keySize: this.opts.keySize,
      keys: this.opts.keys,
      fit: [...byStep.values()].map((e) => ({ step: strip(e.step), frames: e.frames })),
      validation: this.records.filter((r) => r.frames).map((r) => ({ step: strip(r.step), frames: r.frames! })),
      result: this.result
        ? {
            durationMs: this.result.durationMs,
            refined: this.result.refined,
            verdict: this.result.keyboard ? { pass: this.result.keyboard.verdict.pass, keys: this.result.keyboard.verdict.keys.map((k) => ({ id: k.id, dxPx: k.dxPx, dyPx: k.dyPx, hit: k.hit })) } : null,
            engines: this.result.calibration.engines ?? null,
          }
        : null,
      ...extra,
    };
  }

  /** Fit the models (call when phase === 'fitting'; the UI defers it one paint). */
  fit() {
    if (this.phase !== 'fitting') return;
    try {
      const cal = fitGazeCalibration(this.samples, this.opts.mode, this.opts.viewport);
      if (this.calibration) cal.createdAt = this.calibration.createdAt;
      this.calibration = cal;
      // After refinement only the weak targets are re-validated.
      const queue = this.refined && this.revalidateQueue.length ? this.revalidateQueue : this.plan.validate;
      this.startQueue('validate', queue);
    } catch (err) {
      this.fail(err instanceof Error ? err.message : 'The calibration model could not be fitted.');
    }
  }

  private revalidateQueue: CalibrationStep[] = [];
  private keyMode = false;

  private finishKeyboard() {
    const cal = this.calibration!;
    const vp = this.opts.viewport;
    // Choose engine A or B on the validation keys (independent of the fit), then
    // re-predict EVERY validation key with the final model — keys validated before a
    // refinement must not keep the predictions of the earlier model.
    chooseEngineOnKeys(cal, this.records, vp);
    for (const r of this.records) if (r.frames) r.predictions = r.frames.map((ff) => predictCalibrated(cal, ff)).filter((p): p is Point2 => p !== null);
    const report = buildQualityReport(this.records, vp, this.opts.keySize);
    const preds = new Map<string, Point2[]>();
    const results = this.records
      .filter((r) => r.step.key && r.step.session === 'neutral')
      .map((r) => {
        preds.set(r.step.key!.id, r.predictions);
        return validateKey(r.step.key!, r.predictions, vp);
      })
      .filter((r): r is NonNullable<typeof r> => r !== null);
    const raw = keyboardVerdict(results, this.opts.keys);

    if (!raw.pass && this.refinesLeft > 0 && raw.weak.length > 0) {
      const used = new Set([...this.plan.fit, ...this.plan.validate].map((s) => s.key?.id).filter((x): x is string => !!x));
      const extra = refinementKeys(raw.weak, this.opts.keys, used).map((k, i) => ({
        ...this.plan.fit[0],
        id: `fit-neutral-refine-${this.plan.fit.length + i}`,
        target: keyCenter(k),
        key: k,
      }));
      if (extra.length) {
        this.refinesLeft--;
        this.refined = true;
        const weak = new Set(raw.weak);
        this.revalidateQueue = this.plan.validate.filter((s) => s.key && weak.has(s.key.id));
        this.plan = { fit: [...this.plan.fit, ...extra], validate: this.plan.validate };
        this.startQueue('calibrate', extra);
        return;
      }
    }

    // Residual correction over the keyboard — kept only if it helps held-out keys.
    const regional = chooseRegional(results, vp, preds);
    cal.regional = regional.correction;
    const verdict = regional.correction ? keyboardVerdict(regional.heldOut, this.opts.keys) : raw;
    const model = cal.models.both ?? cal.models.left ?? cal.models.right;
    const durationMs = this.lastT - (this.t0 ?? this.lastT);
    cal.durationMs = durationMs;
    const fitTargets = new Set(this.samples.filter((s) => s.step.session === 'neutral').map((s) => targetKey(s.step.target))).size;
    this.result = {
      calibration: cal,
      report,
      durationMs,
      refined: this.refined,
      validationPassed: verdict.pass,
      keyboard: {
        verdict,
        regional: { kind: regional.kind, looBeforePx: regional.looBeforePx, looAfterPx: regional.looAfterPx },
        fitTargets,
        headCompensation: model?.kind !== 'eye',
      },
    };
    this.phase = 'done';
  }

  private finishValidation() {
    if (this.keyMode) return this.finishKeyboard();
    const cal = this.calibration!;
    const report = buildQualityReport(this.records, this.opts.viewport, this.opts.keySize);
    const verdict = validationPasses(report, this.opts.viewport, this.opts.keySize);
    if (!verdict.pass && this.refinesLeft > 0 && verdict.weak.length > 0) {
      const already = [...new Set(this.samples.map((s) => targetKey(s.step.target)))].map((k) => {
        const [x, y] = k.split(',').map(Number);
        return { x, y };
      });
      const extra = refinementSteps(verdict.weak, already, this.opts.keyboard);
      if (extra.length) {
        this.refinesLeft--;
        this.refined = true;
        const weakKeys = new Set(verdict.weak.map(targetKey));
        this.revalidateQueue = this.plan.validate.filter((s) => weakKeys.has(targetKey(s.target)));
        this.plan = { fit: [...this.plan.fit, ...extra], validate: this.plan.validate };
        this.startQueue('calibrate', extra);
        return;
      }
    }
    const durationMs = this.lastT - (this.t0 ?? this.lastT);
    cal.durationMs = durationMs;
    this.result = { calibration: cal, report, durationMs, refined: this.refined, validationPassed: verdict.pass };
    this.phase = 'done';
  }
}
