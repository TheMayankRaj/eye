/**
 * End-to-end SYNTHETIC typing simulation:
 *
 *   simulated face (3D head/eye model + landmark noise + blinks)
 *     → real feature extraction → real GazePipeline (V1 / V2 / V3 / V4)
 *     → real SelectionEngine (V4: evidence classifier + dwell state machine;
 *       V3: Snap to Item, adaptive dwell, zoom; V2; V1)
 *     → static on-screen QWERTY rectangles
 *
 * The simulated user looks at the centre of each intended key until something
 * is selected, never corrects mistakes, and blinks at a natural rate. For a
 * repeated letter the user glances up at the text for `rearmLookMs` first (the
 * explicit re-activation V4 requires; harmless for the other engines). It
 * measures the interaction logic under controlled conditions — not real-world
 * webcam accuracy.
 */
import type { KeyRectN } from '../src/calibration/keyboardCalibration';
import type { GazeCalibration } from '../src/calibration/calibrationEngine';
import { qwertyAdjacent } from '../src/benchmark/metrics';
import { SelectionEngine, staticTargets, type EngineConfig, type SelectionOutput, type SelectionSample } from '../src/interaction/selectionEngine';
import type { TargetRect } from '../src/keyboard/keyTargetScoring';
import { DEFAULT_ZOOM } from '../src/keyboard/keyboardZoom';
import { DEFAULT_FIXATION, FixationDetector } from '../src/tracking/fixationDetector';
import { GazePipeline, type FilterKind } from '../src/tracking/gazePipeline';
import type { Point2 } from '../src/utils/gazeEstimator';
import { FULL_KEYBOARD, V4_LETTER_LAYOUT, type KeyRow } from '../src/utils/keyboard';
import { sessionHead, simulateFeatures, type SimSubject, type Viewport } from './synthetic';

export type Engine = 'v5' | 'v4' | 'v3' | 'v2' | 'legacy';

/**
 * 'v5': the permanent full keyboard (5 rows incl. digits) laid out like the app at
 *       64 % of the viewport height, with the three suggestion cards above it.
 * 'v4': the old four-row letter keyboard in the V4 region (for old-vs-new comparisons).
 */
export type SimLayout = 'v5' | 'v4';

const GAP = 10;
/** Keyboard region (normalised) as laid out by global.css (app padding 18/14 px, --kb-frac 0.64). */
export function keyboardRegion(vp: Viewport, layout: SimLayout = 'v5') {
  if (layout === 'v4') return { x: 0.04, y: 0.55, w: 0.92, h: 0.4 };
  const h = Math.max(300, 0.64 * vp.height);
  return { x: 18 / vp.width, y: (vp.height - 14 - h) / vp.height, w: 1 - 36 / vp.width, h: h / vp.height };
}

function rowsRects(rows: KeyRow[], vp: Viewport, region: { x: number; y: number; w: number; h: number }, gap: number): TargetRect[] {
  const x0 = region.x * vp.width;
  const y0 = region.y * vp.height;
  const unit = (region.w * vp.width) / 20;
  const rowH = (region.h * vp.height - gap * (rows.length - 1)) / rows.length;
  const out: TargetRect[] = [];
  rows.forEach((row, r) => {
    let u = row.offset ?? 0;
    for (const k of row.keys) {
      out.push({ id: `kb-${k.id}`, left: x0 + u * unit + gap / 2, top: y0 + r * (rowH + gap), width: k.span * unit - gap, height: rowH });
      u += k.span;
    }
  });
  return out;
}

/** The three suggestion cards directly above the V5 keyboard. */
export function suggestionRects(vp: Viewport): TargetRect[] {
  const reg = keyboardRegion(vp, 'v5');
  const h = Math.min(92, Math.max(60, 0.085 * vp.height));
  const top = reg.y * vp.height - GAP - h;
  const W = reg.w * vp.width;
  const w = (W - 2 * GAP) / 3;
  return [0, 1, 2].map((i) => ({ id: `sugg-${i}`, left: reg.x * vp.width + i * (w + GAP), top, width: w, height: h }));
}

/** Key rectangles laid out like the app (20 half-key columns). V5 includes the suggestion cards. */
export function keyboardRects(vp: Viewport, layout: SimLayout = 'v5'): TargetRect[] {
  if (layout === 'v4') return rowsRects(V4_LETTER_LAYOUT, vp, keyboardRegion(vp, 'v4'), 8);
  return [...suggestionRects(vp), ...rowsRects(FULL_KEYBOARD, vp, keyboardRegion(vp, 'v5'), GAP)];
}

/** Calibration / validation targets in normalised units: character keys, Space and (V5) the suggestion cards. */
export function keyboardKeysN(vp: Viewport, layout: SimLayout = 'v5'): KeyRectN[] {
  return keyboardRects(vp, layout)
    .filter((r) => r.id.startsWith('kb-char-') || r.id === 'kb-space' || r.id.startsWith('sugg-'))
    .map((r) => ({ id: r.id, x: r.left / vp.width, y: r.top / vp.height, w: r.width / vp.width, h: r.height / vp.height }));
}

/** Where the simulated user looks to "look away" (the message text above everything). */
export const awayPoint = (layout: SimLayout = 'v5'): Point2 => (layout === 'v4' ? { x: 0.5, y: 0.3 } : { x: 0.5, y: 0.14 });

/** '①②③' in a phrase stand for "look at suggestion card 1/2/3". */
export const SUGGESTION_CHARS = '①②③';
const charId = (c: string) => {
  const si = SUGGESTION_CHARS.indexOf(c);
  if (si >= 0) return `sugg-${si}`;
  return c === ' ' ? 'kb-space' : `kb-char-${c.codePointAt(0)}`;
};
const idChar = (id: string) =>
  id === 'kb-space' ? ' ' : id.startsWith('sugg-') ? SUGGESTION_CHARS[Number(id.slice(5))] : id.startsWith('kb-char-') ? String.fromCodePoint(Number(id.slice(8))) : `[${id.replace(/^kb-/, '')}]`;

export interface TypingSimOptions {
  engine: Engine;
  calibration: GazeCalibration;
  subject: SimSubject;
  vp: Viewport;
  rand: () => number;
  fps?: number;
  /** Mean time between natural blinks (ms); 0 disables blinking. */
  blinkIntervalMs?: number;
  /** Blink duration range (ms). */
  blinkMs?: [number, number];
  /** Blink depth range (fraction of full closure); < 1 models partial blinks / squints. */
  blinkDepth?: [number, number];
  /** Give up on a character after this long. */
  maxCharMs?: number;
  /** Time the eyes need to reach the next key. */
  saccadeMs?: number;
  zoom?: boolean;
  snapping?: boolean;
  /**
   * Extra error applied to the pipeline's filtered gaze before selection
   * (models real-world calibration bias / webcam noise the synthetic face lacks).
   * Fixation is re-detected on the perturbed point.
   */
  perturb?: (p: Point2, t: number) => Point2;
  /** Look-away before a repeated letter (ms). */
  rearmLookMs?: number;
  /** Look at the text between every character (prompted letter test), ms. */
  restLookMs?: number;
  /** Keyboard geometry (default 'v5', the full keyboard). */
  layout?: SimLayout;
  /** Head behaviour while typing: 'still' (default) or 'moving' (slow ±9° yaw / ±6° pitch circle, ~12 s period). */
  head?: 'still' | 'moving';
  /** Overrides for the selection engine config (parameter studies). */
  engineConfig?: Partial<EngineConfig>;
  /** Per-frame selection output (debugging). */
  /** Per frame: selection output, time, intended key id, the point actually looked at, and ms since that point last changed (saccade). */
  onFrame?: (out: SelectionOutput, t: number, target: string, look: Point2, lookAgeMs: number) => void;
  /** Per-letter outcome log (for confusion matrices). `highlightMs`: eyes landed → intended key highlighted (QWERTY only). */
  onChar?: (intended: string, committed: string | null, ms: number, highlightMs?: number | null) => void;
}

export interface TypingSimResult {
  intended: string;
  typed: string;
  correct: number;
  wrong: number;
  adjacent: number;
  missed: number;
  /** Wrong selections made while the lid was visibly closing/closed or within 300 ms after the blink. */
  blinkErrors: number;
  blinks: number;
  zooms: number;
  durationMs: number;
  /** Character error rate (Levenshtein / intended length). */
  cer: number;
  wpm: number;
}

function levenshtein(a: string, b: string) {
  const d = Array.from({ length: a.length + 1 }, (_, i) => [i, ...Array(b.length).fill(0)]);
  for (let j = 1; j <= b.length; j++) d[0][j] = j;
  for (let i = 1; i <= a.length; i++)
    for (let j = 1; j <= b.length; j++) d[i][j] = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
  return d[a.length][b.length];
}

export function simulateTyping(phrase: string, o: TypingSimOptions): TypingSimResult {
  const fps = o.fps ?? 30;
  const dt = 1000 / fps;
  const layout = o.layout ?? 'v5';
  const rects = keyboardRects(o.vp, layout);
  const byId = new Map(rects.map((r) => [r.id, r]));
  const center = (id: string): Point2 => {
    const r = byId.get(id)!;
    return { x: (r.left + r.width / 2) / o.vp.width, y: (r.top + r.height / 2) / o.vp.height };
  };
  const filter: FilterKind = o.engine === 'v3' || o.engine === 'v4' || o.engine === 'v5' ? 'kalman' : o.engine === 'v2' ? 'one-euro' : 'ema';
  const pipeline = new GazePipeline({ engine: o.engine, filter });
  pipeline.setCalibration(o.calibration);
  const engine = new SelectionEngine({
    engine: o.engine,
    dwell: o.engine === 'legacy' ? { dwellMs: 1000, allowRepeat: true } : {},
    scoring: { snapping: o.snapping ?? true },
    fixation: DEFAULT_FIXATION,
    zoom: { ...DEFAULT_ZOOM, enabled: o.zoom ?? o.engine === 'v3' },
    snapToItem: o.snapping ?? true,
    ...o.engineConfig,
  });
  const targets = staticTargets(rects, { zoomable: (id) => id.startsWith('kb-char-') });
  const fixDet = new FixationDetector(DEFAULT_FIXATION);
  fixDet.setViewport(o.vp.width, o.vp.height);

  const text = phrase.toLowerCase();
  let typed = '';
  let correct = 0;
  let wrong = 0;
  let adjacent = 0;
  let missed = 0;
  let blinkErrors = 0;
  let blinks = 0;
  let zooms = 0;
  let t = 0;
  let frame = 0;
  let prevLook = center(charId(text[0]));
  const blinkMs = o.blinkMs ?? [150, 260];
  const nextBlinkIn = () => (o.blinkIntervalMs ? -Math.log(Math.max(o.rand(), 1e-6)) * o.blinkIntervalMs : Infinity);
  let blinkAt = nextBlinkIn();
  let blinkEnd = -Infinity;
  let blinkLen = 0;
  let blinkDepth = 1;
  const depthRange = o.blinkDepth ?? [1, 1];
  let preBlinkFocusAtClose: string | null = null;

  let lastLook: Point2 | null = null;
  let lookSince = 0;
  const step = (look: Point2): string | null => {
    if (!lastLook || lastLook.x !== look.x || lastLook.y !== look.y) {
      lastLook = look;
      lookSince = t;
    }
    // Blink schedule (openness falls and recovers over the blink).
    if (t >= blinkAt && t > blinkEnd) {
      blinkLen = blinkMs[0] + o.rand() * (blinkMs[1] - blinkMs[0]);
      blinkEnd = blinkAt + blinkLen;
      blinkDepth = depthRange[0] + o.rand() * (depthRange[1] - depthRange[0]);
      blinkAt = blinkEnd + Math.max(nextBlinkIn(), 600);
      blinks++;
    }
    const baseL = o.subject.opts.opennessLeft ?? 0.3;
    const baseR = o.subject.opts.opennessRight ?? 0.3;
    let closure = 0;
    const inBlink = t <= blinkEnd && t >= blinkEnd - blinkLen;
    if (inBlink) {
      const ph = (t - (blinkEnd - blinkLen)) / blinkLen; // 0 → 1
      closure = blinkDepth * Math.sin(Math.PI * Math.min(Math.max(ph, 0), 1));
    }
    // 'moving': one slow head circle every 360 frames (12 s at 30 fps).
    const head = o.head === 'moving' ? sessionHead('circle', frame % 360, 360, o.subject.base, o.rand) : sessionHead('neutral', frame, 60, o.subject.base, o.rand);
    const f = simulateFeatures(look, head, o.vp, {
      ...o.subject.opts,
      rand: o.rand,
      opennessLeft: baseL - (baseL - 0.02) * closure,
      opennessRight: baseR - (baseR - 0.02) * closure,
    });
    const g = pipeline.process({ t, captureT: t, faceDetected: true, features: f }, o.vp);
    let gp = g.point;
    let fixation = g.fixation;
    if (o.perturb) {
      gp = gp ? o.perturb(gp, t) : null;
      fixation = fixDet.update(gp, t, g.status === 'blink' ? 'blink' : gp ? 'ok' : 'lost');
    }
    const s: SelectionSample = {
      source: 'eye',
      t: g.t,
      captureT: g.captureT,
      point: gp,
      raw: g.raw,
      confidence: g.confidence,
      fixation,
      blocked: g.status === 'out-of-range' || g.status === 'off-screen' || g.status === 'low-confidence' || g.status === 'uncalibrated' || g.status === 'no-eyes',
      paused: g.status !== 'ok',
      blink: g.status === 'blink',
      closed: g.status === 'eyes-closed',
    };
    const out = engine.update(s, targets, o.vp, t);
    o.onFrame?.(out, t, currentId, look, t - lookSince);
    if (firstFocusAt === null && out.focusId === currentId) firstFocusAt = t;
    t += dt;
    frame++;
    if (out.zoom) {
      // The zoomed keys are large: the user picks the intended one if offered, else goes back.
      zooms++;
      t += 900;
      engine.zoomClosed(t);
      return out.zoom.ids.includes(currentId) ? currentId : null;
    }
    // Blink-caused: a wrong selection while the lid is visibly moving (> 10 % closure)
    // or within 300 ms after the blink ended, that differs from the key being
    // dwelt on just before the lid started to close (i.e. the blink changed the
    // outcome). A wrong key that was already being selected before the blink is
    // a gaze-estimation error, counted under `wrong` only.
    const afterBlink = t > blinkEnd && t - blinkEnd < 300;
    if (out.selected && ((inBlink && closure > 0.1) || afterBlink) && out.selected !== currentId && out.selected !== preBlinkFocusAtClose) blinkErrors++;
    if (!(inBlink && closure > 0.1) && !afterBlink) preBlinkFocusAtClose = out.focusId;
    return out.selected;
  };

  let currentId = '';
  let firstFocusAt: number | null = null;
  const away = awayPoint(layout); // the message text above the keyboard

  for (let i = 0; i < text.length; i++) {
    currentId = charId(text[i]);
    const target = center(currentId);
    if (i > 0 && (o.restLookMs || text[i] === text[i - 1])) {
      const until = t + Math.max(o.restLookMs ?? 0, text[i] === text[i - 1] ? (o.rearmLookMs ?? 350) : 0);
      while (t < until) step(away);
      prevLook = away;
    }
    const start = t;
    firstFocusAt = null;
    let selected: string | null = null;
    while (t - start < (o.maxCharMs ?? 8000)) {
      const look = t - start < (o.saccadeMs ?? 120) ? prevLook : target;
      selected = step(look);
      if (selected) break;
    }
    prevLook = target;
    const landed = start + (o.saccadeMs ?? 120);
    o.onChar?.(text[i], selected ? idChar(selected) : null, t - start, firstFocusAt === null ? null : Math.max(firstFocusAt - landed, 0));
    if (!selected) {
      missed++;
      continue;
    }
    const c = idChar(selected);
    typed += c;
    if (selected === currentId) correct++;
    else {
      wrong++;
      if (qwertyAdjacent(c, text[i])) adjacent++;
    }
  }
  const minutes = t / 60000;
  return {
    intended: text,
    typed,
    correct,
    wrong,
    adjacent,
    missed,
    blinkErrors,
    blinks,
    zooms,
    durationMs: t,
    cer: levenshtein(text, typed) / Math.max(text.length, 1),
    wpm: minutes > 0 ? correct / 5 / minutes : 0,
  };
}
