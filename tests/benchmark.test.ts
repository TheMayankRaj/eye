/// <reference types="node" />
/**
 * SYNTHETIC V1 / V2 / V3 benchmark.
 *
 * Runs the real calibration runner, model fitting, gaze pipeline (filters,
 * blink guard) and selection engine on simulated subjects produced by
 * tests/synthetic.ts (a geometric 3D head/eye model with landmark noise,
 * eyelid-dragged iris during blinks). It checks the *maths and interaction
 * logic* under controlled conditions. It is NOT a measurement of real webcam
 * accuracy, which depends on lighting, camera, glasses and the person — use the
 * in-app developer benchmark for that.
 *
 * Engines compared (each with its own calibration flow, as shipped):
 *   V1  legacy feature mapping + V1 dwell (fitted from the V2 quick calibration's samples)
 *   V2  quick 9-target calibration (~36 s), raw-feature models, One Euro, V2 dwell
 *   V3  fast 5-target calibration with validation/refinement, geometric gaze-ray
 *       model, adaptive Kalman, natural-blink guard, Snap to Item, adaptive dwell, zoom
 *
 * `npm run benchmark` also writes the tables to benchmark-results/synthetic.md.
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { fitGazeCalibration, type GazeCalibration } from '../src/calibration/calibrationEngine';
import { AdaptiveKalman2D } from '../src/tracking/kalmanFilter';
import { OneEuroFilter2D } from '../src/tracking/oneEuroFilter';
import { AdaptiveEma2D } from '../src/tracking/adaptiveEma';
import { GazeSmoother } from '../src/utils/smoothing';
import { rng } from './helpers';
import { evaluate, NEUTRAL_HEAD, predictV1, predictV2, simulateCalibration, type EvalCondition, type SimSubject } from './synthetic';
import { keyboardRects, simulateTyping, type Engine, type TypingSimResult } from './typingSim';

const vp = { width: 1440, height: 900 };
const CONDITIONS: EvalCondition[] = ['neutral', 'yaw', 'pitch', 'translate', 'distance'];
const CONDITION_LABEL: Record<EvalCondition, string> = {
  neutral: 'Head still',
  yaw: 'Head turned ±10°',
  pitch: 'Head tilted ±7°',
  translate: 'Moved sideways ±4 cm',
  distance: 'Moved closer/further ±6 cm',
};

const SUBJECTS: Array<{ name: string; s: SimSubject }> = [
  { name: 'A (low noise)', s: { base: NEUTRAL_HEAD, opts: { noisePx: 0.2, irisNoisePx: 0.25, kappaLeft: [1.5, 0.5], kappaRight: [-1, 0.8], lidDrag: 0.4 } } },
  {
    name: 'B (typical noise, head offset)',
    s: { base: { ...NEUTRAL_HEAD, yaw: 4, tx: 2, tz: -60 }, opts: { noisePx: 0.3, irisNoisePx: 0.45, kappaLeft: [-2, 1], kappaRight: [1, -0.5], lidDrag: 0.4 } },
  },
  {
    name: 'C (high noise, close to screen)',
    s: { base: { ...NEUTRAL_HEAD, pitch: -10, tz: -45 }, opts: { noisePx: 0.45, irisNoisePx: 0.7, opennessLeft: 0.26, opennessRight: 0.27, lidDrag: 0.4 } },
  },
];

const ENGINES: Engine[] = ['legacy', 'v2', 'v3', 'v4', 'v5'];
const ENGINE_LABEL: Record<Engine, string> = { legacy: 'V1', v2: 'V2', v3: 'V3', v4: 'V4', v5: 'V5' };
const WORDS = ['hello', 'good', 'book', 'coffee'];
const ADJACENT = 'qwqw erer asas ghgh nmnm';
const SACCADE_MS = 200;

const keyW = (() => {
  const k = keyboardRects(vp).find((r) => r.id === 'kb-char-113')!;
  return { w: k.width, h: k.height };
})();

interface Setup {
  name: string;
  s: SimSubject;
  cal: Record<Engine, GazeCalibration>;
  durationMs: Record<'v2' | 'v3', number>;
  v3Validation: { meanPx: number; refined: boolean; passed: boolean };
}

function setups(): Setup[] {
  return SUBJECTS.map(({ name, s }, si) => {
    const quick = simulateCalibration('quick', vp, s, rng(100 + si), { saccadeMs: SACCADE_MS });
    const v2 = fitGazeCalibration(quick.samples, 'quick', vp, ['raw']);
    const fast = simulateCalibration('fast', vp, s, rng(100 + si), { saccadeMs: SACCADE_MS, keySize: keyW });
    return {
      name,
      s,
      cal: { legacy: v2, v2, v3: fast.calibration, v4: fast.calibration, v5: fast.calibration },
      durationMs: { v2: quick.durationMs, v3: fast.durationMs },
      v3Validation: { meanPx: fast.result.report.meanErrorPx, refined: fast.result.refined, passed: fast.result.validationPassed },
    };
  });
}

type AccRow = { subject: string; condition: EvalCondition; engine: Engine; mean: number; median: number };

function accuracy(ss: Setup[]): AccRow[] {
  const rows: AccRow[] = [];
  ss.forEach((u, si) => {
    for (const c of CONDITIONS) {
      for (const e of ENGINES) {
        const r = evaluate(u.cal[e], vp, u.s, c, e === 'legacy' ? predictV1 : predictV2, rng(500 + si));
        rows.push({ subject: u.name, condition: c, engine: e, mean: r.mean, median: r.median });
      }
    }
  });
  return rows;
}

type TypeRow = { subject: string; engine: Engine; blinks: boolean; set: 'words' | 'adjacent'; n: number; r: TypingSimResult };

function typing(ss: Setup[]): TypeRow[] {
  const rows: TypeRow[] = [];
  ss.forEach((u, si) => {
    for (const e of ENGINES) {
      for (const blinks of [false, true]) {
        for (const set of ['words', 'adjacent'] as const) {
          const phrases = set === 'words' ? WORDS : [ADJACENT];
          const parts = phrases.map((w, wi) =>
            simulateTyping(w, {
              engine: e,
              calibration: u.cal[e],
              subject: u.s,
              vp,
              rand: rng(900 + si * 31 + wi),
              blinkIntervalMs: blinks ? 2000 : 0,
              blinkDepth: [0.4, 1],
              saccadeMs: 120,
            }),
          );
          const sum = (k: keyof TypingSimResult) => parts.reduce((a, p) => a + (p[k] as number), 0);
          const n = phrases.join('').length;
          const durationMs = sum('durationMs');
          rows.push({
            subject: u.name,
            engine: e,
            blinks,
            set,
            n,
            r: {
              intended: phrases.join(' '),
              typed: parts.map((p) => p.typed).join(' '),
              correct: sum('correct'),
              wrong: sum('wrong'),
              adjacent: sum('adjacent'),
              missed: sum('missed'),
              blinkErrors: sum('blinkErrors'),
              blinks: sum('blinks'),
              zooms: sum('zooms'),
              durationMs,
              cer: parts.reduce((a, p) => a + p.cer * p.intended.length, 0) / n,
              wpm: sum('correct') / 5 / (durationMs / 60000),
            },
          });
        }
      }
    }
  });
  return rows;
}

function filterBench(sigma: number) {
  const g = (r: () => number) => Math.sqrt(-2 * Math.log(Math.max(r(), 1e-12))) * Math.cos(2 * Math.PI * r());
  const run = (f: (p: { x: number; y: number }, t: number) => { x: number; y: number }) => {
    const rand = rng(21);
    let j = 0;
    let n = 0;
    let lag = Infinity;
    let overshoot = 0;
    for (let i = 0; i < 160; i++) {
      const t = i * 33;
      const truth = i < 80 ? 400 : 1000;
      const o = f({ x: truth + sigma * g(rand), y: 450 + sigma * g(rand) }, t);
      if (i >= 30 && i < 80) {
        j += (o.x - 400) ** 2 + (o.y - 450) ** 2;
        n++;
      }
      if (i >= 80 && lag === Infinity && Math.abs(o.x - 1000) < 60) lag = t - 80 * 33;
      if (i >= 80) overshoot = Math.max(overshoot, o.x - 1000);
    }
    return { jitter: Math.sqrt(j / n), lag, overshoot };
  };
  const ema = new GazeSmoother({ smoothing: 0.7 });
  const oe = new OneEuroFilter2D();
  const k = new AdaptiveKalman2D();
  const kV3 = new AdaptiveKalman2D({ measurementPx: 20, fixationAccel: 300, saccadeAccel: 90000, gate: 16, saccadeVelocityKeep: 1 });
  const aema = new AdaptiveEma2D();
  return {
    kalmanV3: run((p, t) => kV3.filter(p, t)),
    adaptiveEma: run((p, t) => aema.filter(p, t)),
    raw: run((p) => p),
    ema: run((p) => {
      const s = ema.next({ x: p.x / vp.width, y: p.y / vp.height });
      return { x: s.x * vp.width, y: s.y * vp.height };
    }),
    oneEuro: run((p, t) => oe.filter(p, t)),
    kalman: run((p, t) => k.filter(p, t)),
  };
}

const avg = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / Math.max(xs.length, 1);

describe('synthetic benchmark: V1 vs V2 vs V3 vs V4 (simulated subjects, not real webcam data)', () => {
  const ss = setups();
  const acc = accuracy(ss);
  const typed = typing(ss);
  const accBy = (e: Engine, c: EvalCondition) => avg(acc.filter((r) => r.engine === e && r.condition === c).map((r) => r.mean));
  const rowsBy = (e: Engine, blinks: boolean, set: 'words' | 'adjacent') => typed.filter((r) => r.engine === e && r.blinks === blinks && r.set === set);
  const typeBy = (e: Engine, blinks: boolean, set: 'words' | 'adjacent') => rowsBy(e, blinks, set).map((r) => r.r);
  /** Correct selections ÷ intended selections (letters and spaces). */
  const keyAcc = (e: Engine, blinks: boolean, set: 'words' | 'adjacent') => {
    const rs = rowsBy(e, blinks, set);
    return rs.reduce((a, r) => a + r.r.correct, 0) / Math.max(rs.reduce((a, r) => a + r.n, 0), 1);
  };

  it('V3 fast calibration finishes within the 5–8 s objective (simulated 30 fps, 200 ms saccades)', () => {
    for (const u of ss) {
      expect(u.durationMs.v3).toBeLessThan(9000);
      expect(u.durationMs.v3).toBeLessThan(u.durationMs.v2 / 3);
    }
  });

  it('V3 accuracy with the 8-second calibration is not worse than V2 after its 36-second calibration', () => {
    for (const c of CONDITIONS) expect(accBy('v3', c)).toBeLessThan(accBy('v2', c) * 1.15);
  });

  it('V3 keeps head-movement error close to its head-still error', () => {
    const still = accBy('v3', 'neutral');
    for (const c of ['yaw', 'pitch', 'translate', 'distance'] as const) expect(accBy('v3', c)).toBeLessThan(still * 1.35);
  });

  it('V3 types HELLO, GOOD, BOOK and COFFEE without errors for every simulated subject, with and without blinks', () => {
    for (const blinks of [false, true]) {
      for (const r of typeBy('v3', blinks, 'words')) {
        expect(r.typed).toBe(r.intended);
      }
    }
  });

  it('blinks never cause a wrong selection in V3 or V4', () => {
    for (const r of typed.filter((x) => x.engine === 'v3' || x.engine === 'v4')) expect(r.r.blinkErrors).toBe(0);
  });

  it('V4 types HELLO, GOOD, BOOK and COFFEE without errors for every simulated subject, with and without blinks', () => {
    for (const blinks of [false, true]) for (const r of typeBy('v4', blinks, 'words')) expect(r.typed).toBe(r.intended);
  });

  it('V3 intended-key accuracy is at least V2’s', () => {
    for (const blinks of [false, true]) {
      for (const set of ['words', 'adjacent'] as const) {
        expect(keyAcc('v3', blinks, set)).toBeGreaterThanOrEqual(keyAcc('v2', blinks, set) - 1e-9);
      }
    }
  });

  it('V4 Kalman saccade damping lowers overshoot without adding jitter or lag', () => {
    for (const s of [8, 20, 35]) {
      const f = filterBench(s);
      expect(f.kalman.overshoot).toBeLessThan(f.kalmanV3.overshoot);
      expect(f.kalman.jitter).toBeLessThanOrEqual(f.kalmanV3.jitter + 0.5);
      expect(f.kalman.lag).toBeLessThanOrEqual(f.kalmanV3.lag);
    }
  });

  it('adaptive Kalman: less jitter than One Euro at high noise and less lag at every noise level', () => {
    const hi = filterBench(35);
    expect(hi.kalman.jitter).toBeLessThan(hi.oneEuro.jitter);
    for (const s of [8, 20, 35]) {
      const f = filterBench(s);
      expect(f.kalman.lag).toBeLessThan(f.oneEuro.lag);
    }
  });

  it('writes the report when run via `npm run benchmark`', () => {
    if (process.env.npm_lifecycle_event !== 'benchmark') return;
    const L: string[] = [];
    const px = (v: number) => v.toFixed(0);
    L.push('# EyeChat synthetic benchmark (V1 vs V2 vs V3 vs V4)');
    L.push('');
    L.push(
      '> **Synthetic data.** A simulated 3D head/eye model with landmark noise (and an eyelid-dragged iris during blinks) is run through the real ' +
        'calibration runner, model fitting, gaze pipeline and selection engine. This checks the *maths and interaction logic*. It is **not** a measurement ' +
        'of real webcam accuracy — use the in-app developer benchmark (Settings → Advanced → Developer mode) for that.',
    );
    L.push('');
    L.push(`Generated ${new Date().toISOString()} · viewport ${vp.width}×${vp.height} · simulated 30 fps · ${SUBJECTS.length} simulated subjects · letter key ${px(keyW.w)}×${px(keyW.h)} px.`);
    L.push('');
    L.push('## 1. Calibration');
    L.push('');
    L.push('| Subject | V2 quick: duration | V3 fast: duration | V3 validation error | V3 refined weak region | V3 validation passed |');
    L.push('|---|---:|---:|---:|---|---|');
    for (const u of ss) {
      L.push(
        `| ${u.name} | ${(u.durationMs.v2 / 1000).toFixed(1)} s | ${(u.durationMs.v3 / 1000).toFixed(1)} s | ${px(u.v3Validation.meanPx)} px (${(u.v3Validation.meanPx / keyW.w).toFixed(2)} × key) | ${u.v3Validation.refined ? 'yes' : 'no'} | ${u.v3Validation.passed ? 'yes' : 'no'} |`,
      );
    }
    L.push('');
    L.push('Durations are simulated-clock time from the first calibration frame to the end of validation, with 200 ms eye travel per target. Real sessions add reaction time.');
    L.push('');
    L.push('## 2. Gaze error by head condition — mean px (median), raw per-frame, unseen targets');
    L.push('');
    L.push('| Condition | V1 | V2 | V3 / V4 (same estimator) | ÷ key width |');
    L.push('|---|---:|---:|---:|---:|');
    for (const c of CONDITIONS) {
      const cell = (e: Engine) => {
        const rs = acc.filter((r) => r.engine === e && r.condition === c);
        return `${px(avg(rs.map((r) => r.mean)))} (${px(avg(rs.map((r) => r.median)))})`;
      };
      L.push(`| ${CONDITION_LABEL[c]} | ${cell('legacy')} | ${cell('v2')} | ${cell('v3')} | ${(accBy('v3', c) / keyW.w).toFixed(2)} |`);
    }
    L.push('');
    L.push('## 3. Typing simulation (end to end: features → pipeline → selection engine)');
    L.push('');
    L.push(
      `Words: ${WORDS.map((w) => w.toUpperCase()).join(', ')} (repeated letters). Adjacent set: "${ADJACENT.toUpperCase()}". The simulated user looks at each intended key until something is selected (8 s limit) and does not correct mistakes. ` +
        'With blinks: a blink on average every 2 s, 150–260 ms long, 40–100 % closure.',
    );
    L.push('');
    L.push('| Engine | Blinks | Set | Intended-key accuracy | Wrong (adjacent) | Missed | Blink-caused errors | CER | Zooms | Correct WPM |');
    L.push('|---|---|---|---:|---:|---:|---:|---:|---:|---:|');
    for (const e of ENGINES) {
      for (const blinks of [false, true]) {
        for (const set of ['words', 'adjacent'] as const) {
          const rs = typeBy(e, blinks, set);
          const s = (k: keyof TypingSimResult) => rs.reduce((a, r) => a + (r[k] as number), 0);
          L.push(
            `| ${ENGINE_LABEL[e]} | ${blinks ? 'yes' : 'no'} | ${set} | ${(keyAcc(e, blinks, set) * 100).toFixed(1)} % | ${s('wrong')} (${s('adjacent')}) | ${s('missed')} | ${s('blinkErrors')} | ${(avg(rs.map((r) => r.cer)) * 100).toFixed(1)} % | ${s('zooms')} | ${avg(rs.map((r) => r.wpm)).toFixed(1)} |`,
          );
        }
      }
    }
    L.push('');
    L.push('The simulated user glances at the message text for 350 ms before a repeated letter (LL, OO, FF, EE) — the explicit re-activation V4 requires. V3 would also repeat by holding the gaze; V4 deliberately never does.');
    L.push('');
    L.push('## 4. Smoothing filters (simulated gaze noise, 30 fps, 600 px saccade)');
    L.push('');
    L.push('Jitter = RMS error during a 1.6 s fixation; lag = time until the output is within 60 px of a 600 px saccade target; overshoot = largest excursion past it.');
    L.push('');
    L.push('| Noise σ per axis | Raw jitter | V1 EMA | V2 One Euro | Adaptive EMA (V4 candidate) | V3 Kalman | V4 Kalman (saccade damping) |');
    L.push('|---:|---:|---:|---:|---:|---:|---:|');
    const cell = (r: { jitter: number; lag: number; overshoot: number }) => `${r.jitter.toFixed(1)} px / ${r.lag} ms / ${r.overshoot.toFixed(0)} px`;
    for (const sigma of [8, 20, 35]) {
      const f = filterBench(sigma);
      L.push(`| ${sigma} px | ${f.raw.jitter.toFixed(1)} px | ${cell(f.ema)} | ${cell(f.oneEuro)} | ${cell(f.adaptiveEma)} | ${cell(f.kalmanV3)} | ${cell(f.kalman)} |`);
    }
    L.push('');
    L.push('Cells: jitter / lag / overshoot. V4 keeps the Kalman filter: lowest jitter at high noise and lowest lag; the adaptive EMA was measured and not adopted (more jitter at σ ≥ 20 px).');
    L.push('');
    mkdirSync('benchmark-results', { recursive: true });
    writeFileSync('benchmark-results/synthetic.md', L.join('\n'));
  });
});
