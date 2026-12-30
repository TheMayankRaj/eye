/**
 * Recorded-data benchmark: re-fit gaze models on a calibration recording exported
 * from the app (Calibration report → "Export calibration recording") and measure
 * them on recorded keys that were NOT used for fitting.
 *
 *   1. check keys  — fit on the recorded fit targets, test on the recorded
 *                    validation keys (exactly what the app did);
 *   2. leave-one-key-out — for every recorded key target, fit on all other
 *                    targets (fit + validation) and test on it: ~2× more test
 *                    points from the same recording.
 *
 * Every number is computed from the recording; nothing is simulated.
 */
import { FIT_OPTIONS, fitGazeCalibration, targetKey, type CalibrationStep, type CollectedSample, type GazeCalibration } from '../calibration/calibrationEngine';
import { chooseEngineOnKeys, predictCalibrated, type CalibrationRecording, type RecordedStep } from '../calibration/calibrationRunner';
import { validateKey } from '../calibration/keyboardCalibration';
import type { ModelFamily } from '../tracking/gazeRegression';
import type { Point2 } from '../utils/gazeEstimator';

export interface ReplayVariant {
  id: string;
  label: string;
  aggregate: boolean;
  families?: ModelFamily[];
  /** Re-choose engine A/B on the check keys (as the app does). */
  chooseEngine?: boolean;
}

export const REPLAY_VARIANTS: ReplayVariant[] = [
  { id: 'frames', label: 'Per-frame fit (V5.0)', aggregate: false },
  { id: 'aggregate', label: 'Robust per-target aggregates (V5.1 default)', aggregate: true },
  { id: 'aggregate-geo', label: 'Aggregates, geometric model only', aggregate: true, families: ['geo'] },
  { id: 'aggregate-eye', label: 'Aggregates, eye-only (no head compensation)', aggregate: true, families: ['eye'] },
  { id: 'aggregate-AB', label: 'Aggregates, engine A/B chosen on check keys', aggregate: true, chooseEngine: true },
];

export interface ReplayScore {
  keys: number;
  hits: number;
  meanPx: number;
  medianPx: number;
  p90Px: number;
  medianDxPx: number;
  medianDyPx: number;
  perKey: Array<{ id: string; dxPx: number; dyPx: number; hit: boolean }>;
}

export interface ReplayRow {
  variant: ReplayVariant;
  check: ReplayScore | null;
  loko: ReplayScore | null;
  engine: string;
  error?: string;
}

const q = (v: number[], p: number) => {
  if (!v.length) return NaN;
  const s = [...v].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(p * s.length))];
};

function toSamples(steps: RecordedStep[]): CollectedSample[] {
  return steps.flatMap((r) => r.frames.map((features) => ({ features, step: { ...r.step, key: r.step.key ?? undefined } as unknown as CalibrationStep })));
}

function score(cal: GazeCalibration, tests: RecordedStep[], rec: CalibrationRecording): ReplayScore | null {
  const perKey = tests
    .filter((t) => t.step.key)
    .map((t) => {
      const ps = t.frames.map((f) => predictCalibrated(cal, f)).filter((p): p is Point2 => p !== null);
      const v = validateKey(t.step.key!, ps, rec.viewport);
      return v && { id: t.step.key!.id, dxPx: v.dxPx, dyPx: v.dyPx, hit: v.hit };
    })
    .filter((x): x is NonNullable<typeof x> => !!x);
  if (!perKey.length) return null;
  const e = perKey.map((k) => Math.hypot(k.dxPx, k.dyPx));
  return {
    keys: perKey.length,
    hits: perKey.filter((k) => k.hit).length,
    meanPx: e.reduce((a, b) => a + b, 0) / e.length,
    medianPx: q(e, 0.5),
    p90Px: q(e, 0.9),
    medianDxPx: q(perKey.map((k) => Math.abs(k.dxPx)), 0.5),
    medianDyPx: q(perKey.map((k) => Math.abs(k.dyPx)), 0.5),
    perKey,
  };
}

function fit(steps: RecordedStep[], rec: CalibrationRecording, v: ReplayVariant): GazeCalibration {
  const saved = FIT_OPTIONS.aggregate;
  FIT_OPTIONS.aggregate = v.aggregate;
  try {
    return fitGazeCalibration(toSamples(steps), rec.mode, rec.viewport, v.families);
  } finally {
    FIT_OPTIONS.aggregate = saved;
  }
}

export function replayRecording(rec: CalibrationRecording, variants = REPLAY_VARIANTS): ReplayRow[] {
  if (rec.format !== 'eyechat-calibration-recording') throw new Error('Not an EyeChat calibration recording.');
  const records = (steps: RecordedStep[]) => steps.map((s) => ({ step: { ...s.step, key: s.step.key ?? undefined } as unknown as CalibrationStep, predictions: [], frames: s.frames }));
  return variants.map((v) => {
    try {
      const cal = fit(rec.fit, rec, v);
      if (v.chooseEngine) chooseEngineOnKeys(cal, records(rec.validation), rec.viewport);
      const check = score(cal, rec.validation, rec);
      // Leave-one-key-out over every recorded key target (fit + validation), sweeps always kept.
      const keyed = [...rec.fit, ...rec.validation].filter((s) => s.step.key && s.step.session === 'neutral');
      const results: ReplayScore['perKey'] = [];
      for (const t of keyed) {
        const tk = targetKey(t.step.target);
        const train = [...rec.fit, ...rec.validation].filter((s) => !(s.step.session === 'neutral' && targetKey(s.step.target) === tk));
        try {
          const c = fit(train, rec, v);
          const sc = score(c, [t], rec);
          if (sc) results.push(...sc.perKey);
        } catch {
          /* too few targets left for this fold */
        }
      }
      const e = results.map((k) => Math.hypot(k.dxPx, k.dyPx));
      const loko: ReplayScore | null = results.length
        ? {
            keys: results.length,
            hits: results.filter((k) => k.hit).length,
            meanPx: e.reduce((a, b) => a + b, 0) / e.length,
            medianPx: q(e, 0.5),
            p90Px: q(e, 0.9),
            medianDxPx: q(results.map((k) => Math.abs(k.dxPx)), 0.5),
            medianDyPx: q(results.map((k) => Math.abs(k.dyPx)), 0.5),
            perKey: results,
          }
        : null;
      return { variant: v, check, loko, engine: `${cal.engines?.chosen ?? 'landmark'} · ${cal.models.both?.kind ?? '—'}` };
    } catch (e) {
      return { variant: v, check: null, loko: null, engine: '—', error: e instanceof Error ? e.message : String(e) };
    }
  });
}

export function replayReport(rec: CalibrationRecording, rows: ReplayRow[], source: string): string {
  const fr = (s: ReplayScore | null) =>
    s ? `${s.hits}/${s.keys} | ${Math.round(s.medianPx)} | ${Math.round(s.p90Px)} | ${Math.round(s.medianDxPx)} | ${Math.round(s.medianDyPx)}` : '— | — | — | — | —';
  const frames = (steps: RecordedStep[]) => steps.reduce((a, s) => a + s.frames.length, 0);
  const L = [
    `# EyeChat recorded-data benchmark`,
    '',
    `Source: \`${source}\` · recorded ${rec.createdAt} · viewport ${rec.viewport.width}×${rec.viewport.height} · key ${Math.round(rec.keySize.w)}×${Math.round(rec.keySize.h)} px · ` +
      `${rec.fit.length} fit steps (${frames(rec.fit)} frames) · ${rec.validation.length} check keys (${frames(rec.validation)} frames).`,
    '',
    '**Real webcam data**, re-fitted offline. "Check keys" = fit on the fit targets, test on the recorded validation keys. "Leave-one-key-out" = each recorded key tested by a model fitted on all other targets.',
    '',
    '| Variant | Model | Check keys hit | median px | p90 px | median abs dx | median abs dy | LOKO hit | median px | p90 px | median abs dx | median abs dy |',
    '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ...rows.map((r) => `| ${r.variant.label} | ${r.error ? `error: ${r.error}` : r.engine} | ${fr(r.check)} | ${fr(r.loko)} |`),
  ];
  return L.join('\n') + '\n';
}
