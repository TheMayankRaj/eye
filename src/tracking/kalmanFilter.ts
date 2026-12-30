/**
 * Adaptive constant-velocity Kalman filter for 2D gaze (pixels).
 *
 * During fixation the process noise is small, so measurement jitter is averaged
 * strongly. When the innovation is statistically too large for a fixation
 * (normalised innovation squared above a χ² gate) the filter treats it as a
 * saccade: it switches to a large process noise for a few frames and follows
 * the new position quickly. Uses the real time between frames.
 *
 * The measurement noise is estimated online from the innovations during
 * fixations (bounded around the configured prior), so the filter adapts to the
 * actual jitter of the current user, camera and lighting.
 */
import type { Point2 } from '../utils/gazeEstimator';

export interface KalmanParams {
  /** Measurement noise standard deviation (px). */
  measurementPx: number;
  /** Process acceleration noise during fixation (px/s²). */
  fixationAccel: number;
  /** Process acceleration noise during a detected saccade (px/s²). */
  saccadeAccel: number;
  /** χ² (2 dof) gate on the normalised innovation that signals a saccade. */
  gate: number;
  /**
   * Velocity kept after each saccade-mode frame (1 = none removed). Damping on
   * every saccade frame, not only the last, limits the landing overshoot.
   */
  saccadeVelocityKeep?: number;
}

// saccadeVelocityKeep 0.5 (V4): measured landing overshoot 37→17 px (σ 8) and 56→37 px (σ 20) with unchanged jitter and lag.
export const DEFAULT_KALMAN: KalmanParams = { measurementPx: 20, fixationAccel: 300, saccadeAccel: 90000, gate: 16, saccadeVelocityKeep: 0.5 };

class Axis {
  x = 0;
  v = 0;
  // Covariance [[p00, p01], [p01, p11]]
  p00 = 1e6;
  p01 = 0;
  p11 = 1e6;

  init(z: number, r2: number) {
    this.x = z;
    this.v = 0;
    this.p00 = r2;
    this.p01 = 0;
    this.p11 = 1e6;
  }

  predict(dt: number, q: number) {
    this.x += this.v * dt;
    const dt2 = dt * dt;
    const p00 = this.p00 + 2 * dt * this.p01 + dt2 * this.p11 + (q * dt2 * dt2) / 4;
    const p01 = this.p01 + dt * this.p11 + (q * dt2 * dt) / 2;
    const p11 = this.p11 + q * dt2;
    this.p00 = p00;
    this.p01 = p01;
    this.p11 = p11;
  }

  innovation(z: number, r2: number) {
    const y = z - this.x;
    const s = this.p00 + r2;
    return { y, s };
  }

  correct(y: number, s: number) {
    const k0 = this.p00 / s;
    const k1 = this.p01 / s;
    this.x += k0 * y;
    this.v += k1 * y;
    const p00 = (1 - k0) * this.p00;
    const p01 = (1 - k0) * this.p01;
    const p11 = this.p11 - k1 * this.p01;
    this.p00 = p00;
    this.p01 = p01;
    this.p11 = p11;
  }

  snapshot() {
    return { x: this.x, v: this.v, p00: this.p00, p01: this.p01, p11: this.p11 };
  }

  restore(s: ReturnType<Axis['snapshot']>) {
    Object.assign(this, s);
  }
}

export class AdaptiveKalman2D {
  private ax = new Axis();
  private ay = new Axis();
  private lastT: number | null = null;
  private boost = 0;
  private r2: number;
  /** True if the last update was treated as a saccade. */
  maneuver = false;

  constructor(public params: KalmanParams = DEFAULT_KALMAN) {
    this.r2 = params.measurementPx ** 2;
  }

  setParams(p: Partial<KalmanParams>) {
    this.params = { ...this.params, ...p };
    this.r2 = this.params.measurementPx ** 2;
  }

  /** Current measurement-noise estimate (px, standard deviation). */
  get noisePx() {
    return Math.sqrt(this.r2);
  }

  reset() {
    this.lastT = null;
    this.boost = 0;
    this.maneuver = false;
  }

  filter(p: Point2, tMs: number): Point2 {
    const prior = this.params.measurementPx ** 2;
    const r2 = Math.min(Math.max(this.r2, prior * 0.25), prior * 9);
    if (this.lastT === null || tMs <= this.lastT) {
      this.ax.init(p.x, r2);
      this.ay.init(p.y, r2);
      this.lastT = tMs;
      return { x: p.x, y: p.y };
    }
    const dt = Math.min((tMs - this.lastT) / 1000, 0.25);
    this.lastT = tMs;

    const sx = this.ax.snapshot();
    const sy = this.ay.snapshot();
    const qFix = this.params.fixationAccel ** 2;
    const qSac = this.params.saccadeAccel ** 2;
    const q = this.boost > 0 ? qSac : qFix;
    this.ax.predict(dt, q);
    this.ay.predict(dt, q);
    let ix = this.ax.innovation(p.x, r2);
    let iy = this.ay.innovation(p.y, r2);
    const nis = (ix.y * ix.y) / ix.s + (iy.y * iy.y) / iy.s;
    this.maneuver = false;
    if (nis > this.params.gate && this.boost === 0) {
      // Saccade: redo the prediction with high process noise and keep it for a few frames.
      this.ax.restore(sx);
      this.ay.restore(sy);
      this.ax.predict(dt, qSac);
      this.ay.predict(dt, qSac);
      ix = this.ax.innovation(p.x, r2);
      iy = this.ay.innovation(p.y, r2);
      this.boost = 2;
      this.maneuver = true;
    } else if (this.boost > 0) {
      this.boost--;
      this.maneuver = true;
    } else {
      // Fixation: update the measurement-noise estimate (E[y²] = P + R).
      const rObs = ((ix.y * ix.y + iy.y * iy.y) / 2 - (ix.s - r2 + iy.s - r2) / 2) || 0;
      this.r2 = 0.96 * this.r2 + 0.04 * Math.max(rObs, prior * 0.25);
    }
    this.ax.correct(ix.y, ix.s);
    this.ay.correct(iy.y, iy.s);
    // During a saccade: damp the velocity so the cursor does not overshoot the
    // landing point; at its end damp it strongly.
    if (this.maneuver) {
      const keep = this.boost === 0 ? 0.25 : (this.params.saccadeVelocityKeep ?? 1);
      this.ax.v *= keep;
      this.ay.v *= keep;
    }
    return { x: this.ax.x, y: this.ay.x };
  }
}
