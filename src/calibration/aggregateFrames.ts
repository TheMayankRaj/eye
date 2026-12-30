/**
 * Robust aggregation of calibration frames before regression.
 *
 * Why: the gaze models are fitted by ridge regression with one row per frame.
 * Webcam landmark noise sits in the FEATURES (the regressors), not in the target
 * positions, and noise in the regressors biases the fitted mapping towards the
 * centre ("regression dilution") by var(signal) / (var(signal) + var(noise)) —
 * independent of how many frames are collected. Measured in the simulator: a
 * subject with noisy landmarks had a systematic 68 px key error that vanished
 * (2 px) without noise, and fell as collection time grew.
 *
 * Replacing every `chunk` consecutive frames of one target by their
 * component-wise median divides the per-row noise variance by about `chunk`
 * (and rejects outlier frames) while keeping head-motion variation in the
 * movement sweeps (chunks are short and consecutive).
 */
import type { FrameFeatures } from '../tracking/eyeFeatureExtractor';

type Json = number | string | boolean | null | undefined | Json[] | { [k: string]: Json };

function median(v: number[]): number {
  const s = [...v].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/** Component-wise median of structurally similar values; non-numbers come from the first value. */
function medianOf(values: Json[]): Json {
  const present = values.filter((v) => v !== null && v !== undefined);
  // A part missing in most frames (e.g. one eye occluded) stays missing.
  if (present.length * 2 < values.length || present.length === 0) return values.length ? (values[0] === undefined ? undefined : null) : null;
  const first = present[0];
  if (typeof first === 'number') return median(present.filter((v): v is number => typeof v === 'number' && Number.isFinite(v)));
  if (Array.isArray(first)) return first.map((_, i) => medianOf(present.map((v) => (Array.isArray(v) ? v[i] : undefined))));
  if (typeof first === 'object' && first !== null) {
    const out: { [k: string]: Json } = {};
    for (const k of Object.keys(first)) out[k] = medianOf(present.map((v) => (v as { [k: string]: Json })[k]));
    return out;
  }
  return first;
}

export function aggregateFeatures(frames: FrameFeatures[]): FrameFeatures {
  if (frames.length === 1) return frames[0];
  const agg = medianOf(frames as unknown as Json[]) as unknown as FrameFeatures;
  // Integer / categorical fields must not be averaged.
  if (agg.appearance && frames[0].appearance) agg.appearance.variant = frames[0].appearance.variant;
  agg.pose.source = frames[0].pose.source;
  return agg;
}

/**
 * Group consecutive frames by `key` (target + session), split each group by the
 * engine-B pose variant (frames of different variants are not comparable) and
 * replace every `chunk` consecutive frames by their median. chunk ≤ 1 = unchanged.
 */
export function aggregateSamples<T extends { features: FrameFeatures }>(samples: T[], key: (s: T) => string, chunk: number): T[] {
  if (chunk <= 1) return samples;
  const groups = new Map<string, T[]>();
  for (const s of samples) {
    const k = `${key(s)}|${s.features.appearance?.variant ?? '-'}`;
    const g = groups.get(k);
    if (g) g.push(s);
    else groups.set(k, [s]);
  }
  const out: T[] = [];
  for (const g of groups.values()) {
    const n = Math.max(1, Math.round(g.length / chunk));
    for (let i = 0; i < n; i++) {
      const part = g.slice(Math.floor((i * g.length) / n), Math.floor(((i + 1) * g.length) / n));
      if (part.length) out.push({ ...part[0], features: aggregateFeatures(part.map((p) => p.features)) });
    }
  }
  return out;
}
