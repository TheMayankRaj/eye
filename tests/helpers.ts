import type { GazeFeatures, Landmark } from '../src/utils/gazeEstimator';

export function makeFeatures(p: Partial<Pick<GazeFeatures, 'h' | 'v' | 'openness' | 'yaw' | 'pitch' | 'faceScale'>> & { cx?: number; cy?: number } = {}): GazeFeatures {
  const eye = { h: p.h ?? 0.5, v: p.v ?? 0, openness: p.openness ?? 0.3, width: 0.05, irisCenter: { x: 0.5, y: 0.5 } };
  return {
    h: p.h ?? 0.5,
    v: p.v ?? 0,
    openness: p.openness ?? 0.3,
    yaw: p.yaw ?? 0,
    pitch: p.pitch ?? 0,
    faceCenter: { x: p.cx ?? 0.5, y: p.cy ?? 0.5 },
    faceScale: p.faceScale ?? 0.15,
    left: eye,
    right: eye,
  };
}

/** Deterministic pseudo-random generator (mulberry32). */
export function rng(seed: number) {
  return () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Build a synthetic 478-point face where both irises sit at fraction `h`
 * between the eye corners and `v` eye-widths below the corner line.
 */
export function syntheticFace(h: number, v: number, lidGap = 0.3): Landmark[] {
  const lm: Landmark[] = Array.from({ length: 478 }, () => ({ x: 0.5, y: 0.5, z: 0 }));
  const set = (i: number, x: number, y: number) => (lm[i] = { x, y, z: 0 });
  const eye = (a: number, b: number, x0: number, lids: number[][], iris: number) => {
    const w = 0.06;
    const y = 0.4;
    set(a, x0, y);
    set(b, x0 + w, y);
    for (const [t, btm] of lids) {
      set(t, x0 + w / 2, y - (lidGap * w) / 2);
      set(btm, x0 + w / 2, y + (lidGap * w) / 2);
    }
    set(iris, x0 + h * w, y + v * w);
  };
  eye(33, 133, 0.38, [[159, 145], [158, 153], [160, 144]], 468);
  eye(362, 263, 0.56, [[386, 374], [385, 380], [387, 373]], 473);
  set(1, 0.5, 0.5); // nose
  set(234, 0.3, 0.45);
  set(454, 0.7, 0.45);
  set(10, 0.5, 0.25);
  set(152, 0.5, 0.75);
  return lm;
}
