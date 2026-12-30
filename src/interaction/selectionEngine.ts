/**
 * SelectionEngine — the per-frame interaction logic, free of React and the DOM:
 *
 *   gaze sample → fixation state → Snap to Item scoring → adaptive dwell
 *   → selection / keyboard-zoom request → interaction-cursor state
 *
 * The UI hook (useDwellSelection) feeds it real gaze and DOM targets; the
 * synthetic typing benchmark feeds it simulated gaze and a static key layout.
 * The measured gaze is never modified: snapping only moves the separate
 * interaction cursor and decides which item is the candidate.
 */
import { AdaptiveDwellController, V2_DWELL, type AdaptiveDwellConfig, type DwellPhase, type DwellState } from '../keyboard/adaptiveDwell';
import { chooseTarget, DEFAULT_SCORING, type ScoringConfig, type TargetRect } from '../keyboard/keyTargetScoring';
import { DEFAULT_ZOOM, pickZoomKeys, ZoomTrigger, type ZoomConfig } from '../keyboard/keyboardZoom';
import { DEFAULT_FIXATION, FixationDetector, type FixationConfig, type FixationState } from '../tracking/fixationDetector';
import { DwellController } from '../utils/dwell';
import { classifyTarget, DEFAULT_CLASSIFIER, type ClassifierConfig } from './targetClassifier';
import { DEFAULT_DWELL_MACHINE, DwellStateMachine, type DwellMachineConfig, type DwellMachineState, type GazePhase } from './dwellStateMachine';

/** V5 selection cooldown (spec: 150–250 ms). */
export const V5_COOLDOWN_MS = 200;
import type { Point2 } from '../utils/gazeEstimator';

export interface TargetProvider {
  /** Visible, selectable items near (x, y). */
  nearby(x: number, y: number, radius: number): TargetRect[];
  /** Item under (x, y) (legacy V1 hit-testing). */
  hitTest(x: number, y: number, current: string | null): string | null;
  dwellScale(id: string): number;
  /** Can this item appear in the keyboard zoom (letter keys)? */
  zoomable(id: string): boolean;
  /** Is selection of this item currently allowed (e.g. only "Resume" while paused)? */
  allowed(id: string): boolean;
}

export type SelectionSample =
  | { source: 'mouse'; point: Point2; t: number }
  | {
      source: 'eye';
      t: number;
      /** Camera capture time of the frame (for gaze-to-display latency). */
      captureT: number;
      point: Point2 | null;
      raw: Point2 | null;
      confidence: number;
      fixation: FixationState;
      /** Selection must not proceed (low confidence / outside calibrated range / uncalibrated). */
      blocked: boolean;
      /** Tracking temporarily unreliable (legacy engine pause). */
      paused: boolean;
      /** A natural blink is in progress (progress is frozen). */
      blink: boolean;
      /** Extended eye closure: cancel the active selection. */
      closed: boolean;
    };

export interface SelectionDebug {
  candidateId: string | null;
  ambiguous: boolean;
  progress: number;
  state: DwellState | DwellMachineState | 'legacy';
  /** V4: classifier evidence was sufficient this frame. */
  advance?: boolean;
  /** V4: positional uncertainty (px) and top key probabilities. */
  sigmaPx?: number;
  probs?: Array<{ id: string; p: number }>;
  zone?: string;
  requiredMs: number;
  fixationMs: number;
  phase: string;
  /** Smoothed camera-capture → cursor-update latency (ms), eye mode only. */
  latencyMs: number | null;
}

export interface EngineConfig {
  engine: 'v5' | 'v4' | 'v3' | 'v2' | 'legacy';
  dwell: Partial<AdaptiveDwellConfig>;
  scoring: Partial<ScoringConfig>;
  /** V4 classifier and dwell state machine overrides. */
  classifier?: Partial<ClassifierConfig>;
  machine?: Partial<DwellMachineConfig>;
  fixation: FixationConfig;
  zoom: ZoomConfig;
  /** Move the interaction cursor onto the candidate item (Snap to Item). */
  snapToItem: boolean;
}

export const DEFAULT_ENGINE_CONFIG: EngineConfig = {
  engine: 'v5',
  dwell: {},
  scoring: {},
  fixation: DEFAULT_FIXATION,
  zoom: DEFAULT_ZOOM,
  snapToItem: true,
};

export type CursorMotion = 'fixation' | 'saccade' | 'unstable' | 'paused';

export interface SelectionOutput {
  visible: boolean;
  /** Interaction cursor (item centre when snapped, otherwise the gaze point). */
  cursor: Point2 | null;
  /** Filtered measured gaze. */
  gaze: Point2 | null;
  raw: Point2 | null;
  snapped: boolean;
  motion: CursorMotion;
  focusId: string | null;
  /** 'candidate' | 'active' | 'locked' | 'repeat' */
  focusState: string;
  progress: number;
  selected: string | null;
  zoom: { at: Point2; ids: string[] } | null;
  debug: SelectionDebug;
}

export class SelectionEngine {
  config: EngineConfig;
  readonly dwell = new AdaptiveDwellController();
  readonly machine = new DwellStateMachine();
  private legacy = new DwellController();
  private mouseFix = new FixationDetector();
  private zoom = new ZoomTrigger();
  private latency: number | null = null;

  constructor(config: Partial<EngineConfig> = {}) {
    this.config = { ...DEFAULT_ENGINE_CONFIG, ...config };
    this.applyConfig();
  }

  setConfig(c: Partial<EngineConfig>) {
    this.config = { ...this.config, ...c };
    this.applyConfig();
  }

  private applyConfig() {
    const c = this.config;
    this.dwell.setConfig({ ...(c.engine === 'v2' ? { ...c.dwell, ...V2_DWELL } : c.dwell) });
    this.legacy.setConfig({ dwellMs: c.dwell.dwellMs ?? 1200, allowRepeat: c.dwell.allowRepeat ?? false });
    const d = c.dwell;
    this.machine.setConfig({
      ...(d.adaptive !== undefined ? { adaptive: d.adaptive } : {}),
      ...(d.dwellMs !== undefined ? { dwellMs: d.dwellMs } : {}),
      ...(d.fastMs !== undefined ? { fastMs: d.fastMs } : {}),
      ...(d.normalMs !== undefined ? { normalMs: d.normalMs } : {}),
      ...(d.slowMs !== undefined ? { slowMs: d.slowMs } : {}),
      ...(d.minConfidence !== undefined ? { minConfidence: d.minConfidence } : {}),
      // V5 spec §12: 150–250 ms selection cooldown (V4 used 350 ms; kept for comparison).
      cooldownMs: c.engine === 'v5' ? V5_COOLDOWN_MS : DEFAULT_DWELL_MACHINE.cooldownMs,
      ...c.machine,
    });
    this.mouseFix.config = c.fixation;
    // The V4 classifier never needs the zoom crutch: ambiguous gaze simply waits.
    this.zoom.config = { ...c.zoom, enabled: c.zoom.enabled && c.engine === 'v3' };
  }

  reset() {
    this.dwell.reset();
    this.machine.reset();
    this.legacy.reset();
    this.zoom.reset();
  }

  /** Tell the engine a zoom view was closed (starts its quiet period). */
  zoomClosed(now: number) {
    this.zoom.closed(now);
  }

  update(sample: SelectionSample | null, targets: TargetProvider, vp: { width: number; height: number }, now: number): SelectionOutput {
    const c = this.config;
    const point = sample?.point ?? null;
    const none = (state: SelectionDebug['state'], phase: string): SelectionOutput => ({
      visible: false,
      cursor: null,
      gaze: null,
      raw: null,
      snapped: false,
      motion: 'paused',
      focusId: null,
      focusState: 'idle',
      progress: 0,
      selected: null,
      zoom: null,
      debug: { candidateId: null, ambiguous: false, progress: 0, state, requiredMs: 0, fixationMs: 0, phase, latencyMs: this.latency },
    });

    if (sample?.source === 'eye' && point) {
      const l = Math.max(now - sample.captureT, 0);
      this.latency = this.latency === null ? l : this.latency * 0.9 + l * 0.1;
    }

    // ---------- Legacy V1 behaviour (benchmark baseline) ----------
    if (c.engine === 'legacy' && sample?.source === 'eye') {
      const ctl = this.legacy;
      if (!point) {
        ctl.update(null, now, true);
        return none('legacy', 'lost');
      }
      let id = sample.paused ? null : targets.hitTest(point.x, point.y, ctl.getCurrent());
      if (id && !targets.allowed(id)) id = null;
      const res = ctl.update(id, now, sample.paused);
      return {
        visible: true,
        cursor: point,
        gaze: point,
        raw: sample.raw,
        snapped: false,
        motion: sample.paused ? 'paused' : 'fixation',
        focusId: res.targetId,
        focusState: res.locked ? 'locked' : 'active',
        progress: res.progress,
        selected: res.selected,
        zoom: null,
        debug: {
          candidateId: res.targetId,
          ambiguous: false,
          progress: res.progress,
          state: 'legacy',
          requiredMs: c.dwell.dwellMs ?? 1200,
          fixationMs: 0,
          phase: sample.paused ? 'paused' : 'legacy',
          latencyMs: this.latency,
        },
      };
    }

    if (c.engine === 'v4' || c.engine === 'v5') return this.updateV4(sample, targets, vp, now, none);

    // ---------- V3 / V2: fixation-gated, scored, adaptive dwell ----------
    const ctl = this.dwell;
    if (!sample || !point) {
      const closed = sample?.source === 'eye' && sample.closed;
      const res = ctl.update({ now, targetId: null, phase: closed ? 'closed' : 'lost', confidence: 0, sampleTime: sample?.t ?? 0, stability: 0 });
      return none(res.state, closed ? 'closed' : 'lost');
    }

    let fix: FixationState;
    let confidence: number;
    let sampleTime: number;
    let phaseOverride: DwellPhase | null = null;
    if (sample.source === 'mouse') {
      this.mouseFix.setViewport(vp.width, vp.height);
      fix = this.mouseFix.update(point, now, 'ok');
      confidence = 1;
      sampleTime = now;
    } else {
      fix = sample.fixation;
      confidence = sample.blocked ? 0 : sample.confidence;
      sampleTime = sample.t;
      if (sample.closed) phaseOverride = 'closed';
      else if (sample.blink) phaseOverride = 'blink';
    }

    const diag = Math.hypot(vp.width, vp.height);
    const stability = 1 - Math.min(fix.dispersionPx / (c.fixation.fixationDispersion * diag), 1);
    const rects = targets.nearby(point.x, point.y, Math.max(140, diag * 0.1)).filter((r) => targets.allowed(r.id));
    const prevProgress = ctl.getCurrent() ? (this.lastProgress ?? 0) : 0;
    const score = chooseTarget(
      rects,
      { point, recent: fix.recent, confidence, previousId: ctl.getCurrent(), progress: prevProgress },
      { ...DEFAULT_SCORING, ...c.scoring },
    );
    const phase: DwellPhase = phaseOverride ?? (score.ambiguous ? 'ambiguous' : fix.state);
    const res = ctl.update({
      now,
      targetId: score.candidateId,
      phase,
      confidence,
      sampleTime,
      stability,
      dwellScale: score.candidateId ? targets.dwellScale(score.candidateId) : 1,
    });
    this.lastProgress = res.progress;

    // Keyboard zoom: steady but ambiguous gaze between letter keys.
    let zoom: SelectionOutput['zoom'] = null;
    if (
      this.zoom.update({
        now,
        ambiguous: score.ambiguous && phaseOverride === null,
        fixating: fix.state === 'fixation' || (fix.state === 'unstable' && stability > 0.4),
        dwellProgress: res.progress,
        ranked: score.scores.map((s) => s.id),
        isZoomable: (id) => targets.zoomable(id),
      })
    ) {
      const at = fix.centroid ?? point;
      const keys = pickZoomKeys(rects, at, (id) => targets.zoomable(id), c.zoom);
      if (keys.length >= 2) {
        zoom = { at, ids: keys.map((k) => k.id) };
        ctl.reset();
      }
    }

    const snapped = c.snapToItem && c.engine === 'v3' && score.snapped && res.targetId === score.candidateId && res.targetId !== null && phaseOverride === null;
    const paused = res.state === 'blocked' || res.state === 'paused' || phaseOverride !== null;
    const motion: CursorMotion = paused ? 'paused' : fix.state === 'saccade' ? 'saccade' : fix.state === 'fixation' ? 'fixation' : 'unstable';
    const focusState =
      res.state === 'locked' ? 'locked' : res.repeating && res.progress > 0 ? 'repeat' : res.state === 'dwelling' || res.state === 'cooldown' ? 'active' : 'candidate';

    return {
      visible: true,
      cursor: snapped ? score.interactionPoint : point,
      gaze: point,
      raw: sample.source === 'eye' ? sample.raw : null,
      snapped,
      motion,
      focusId: res.targetId,
      focusState,
      progress: res.progress,
      selected: res.selected,
      zoom,
      debug: {
        candidateId: score.candidateId,
        ambiguous: score.ambiguous,
        progress: res.progress,
        state: res.state,
        requiredMs: res.requiredMs,
        fixationMs: fix.durationMs,
        phase: phaseOverride ?? fix.state,
        latencyMs: sample.source === 'eye' ? this.latency : null,
      },
    };
  }

  private lastProgress: number | null = null;

  /**
   * V4: probabilistic target classification + explicit dwell state machine.
   * The highlighted, dwelt and committed target is always the machine's target.
   */
  private updateV4(
    sample: SelectionSample | null,
    targets: TargetProvider,
    vp: { width: number; height: number },
    now: number,
    none: (state: SelectionDebug['state'], phase: string) => SelectionOutput,
  ): SelectionOutput {
    const c = this.config;
    const m = this.machine;
    const point = sample?.point ?? null;
    if (!sample || !point) {
      const closed = sample?.source === 'eye' && sample.closed;
      m.update({ now, sampleTime: sample?.t ?? 0, targetId: null, advance: false, phase: closed ? 'closed' : 'lost', confidence: 0, stability: 0 });
        return none(m.state, closed ? 'closed' : 'lost');
    }

    let fix: FixationState;
    let confidence: number;
    let sampleTime: number;
    let interrupt: GazePhase | null = null;
    if (sample.source === 'mouse') {
      this.mouseFix.setViewport(vp.width, vp.height);
      fix = this.mouseFix.update(point, now, 'ok');
      confidence = 1;
      sampleTime = now;
    } else {
      fix = sample.fixation;
      confidence = sample.blocked ? 0 : sample.confidence;
      sampleTime = sample.t;
      if (sample.closed) interrupt = 'closed';
      else if (sample.blink) interrupt = 'blink';
    }

    const diag = Math.hypot(vp.width, vp.height);
    const stability = 1 - Math.min(fix.dispersionPx / (c.fixation.fixationDispersion * diag), 1);
    const rects = targets.nearby(point.x, point.y, Math.max(140, diag * 0.1)).filter((r) => targets.allowed(r.id));
    const cls = classifyTarget(rects, { point, recent: fix.recent, previousId: m.currentTarget }, { ...DEFAULT_CLASSIFIER, ...c.classifier, snapping: c.snapToItem && (c.classifier?.snapping ?? true) });
    const phase: GazePhase = interrupt ?? (fix.state === 'blink' ? 'blink' : fix.state === 'lost' ? 'lost' : fix.state);
    const res = m.update({
      now,
      sampleTime,
      targetId: interrupt ? m.currentTarget : cls.candidateId,
      advance: cls.advance,
      phase,
      confidence,
      stability,
      dwellScale: cls.candidateId ? targets.dwellScale(cls.candidateId) : 1,
    });

    const snapped = cls.snapped && res.targetId === cls.candidateId && res.targetId !== null && interrupt === null;
    const paused = interrupt !== null || res.state === 'BLINK_PAUSED' || res.state === 'TRACKING_LOST' || res.state === 'LOW_CONFIDENCE';
    const motion: CursorMotion = paused ? 'paused' : fix.state === 'saccade' ? 'saccade' : fix.state === 'fixation' ? 'fixation' : 'unstable';
    const focusState = res.locked ? 'locked' : res.state === 'DWELLING' || res.state === 'COMMITTED' || res.state === 'COOLDOWN' ? 'active' : 'candidate';
    return {
      visible: true,
      cursor: snapped ? cls.interactionPoint : point,
      gaze: point,
      raw: sample.source === 'eye' ? sample.raw : null,
      snapped,
      motion,
      focusId: res.targetId,
      focusState,
      progress: res.progress,
      selected: res.selected,
      zoom: null,
      debug: {
        candidateId: cls.candidateId,
        ambiguous: cls.ambiguous,
        progress: res.progress,
        state: res.state,
        advance: cls.advance,
        sigmaPx: cls.sigmaPx,
        probs: cls.probs,
        zone: cls.zone,
        requiredMs: res.requiredMs,
        fixationMs: fix.durationMs,
        phase: interrupt ?? fix.state,
        latencyMs: sample.source === 'eye' ? this.latency : null,
      },
    };
  }
}

/** A TargetProvider over static rectangles (benchmarks, tests). */
export function staticTargets(rects: TargetRect[], opts: { zoomable?: (id: string) => boolean; dwellScale?: (id: string) => number } = {}): TargetProvider {
  return {
    nearby: (x, y, radius) =>
      rects.filter((r) => {
        const dx = Math.max(r.left - x, 0, x - (r.left + r.width));
        const dy = Math.max(r.top - y, 0, y - (r.top + r.height));
        return Math.hypot(dx, dy) <= radius;
      }),
    hitTest: (x, y) => rects.find((r) => x >= r.left && x <= r.left + r.width && y >= r.top && y <= r.top + r.height)?.id ?? null,
    dwellScale: opts.dwellScale ?? (() => 1),
    zoomable: opts.zoomable ?? (() => true),
    allowed: () => true,
  };
}
