import { useEffect, useRef, useState } from 'react';
import type { FrameListener, TrackingFrame } from '../tracking/eyeTracker';
import { cameraDistanceCm } from '../tracking/geometricGaze';

export type GuideState = 'no-face' | 'closer' | 'back' | 'light' | 'glare' | 'center' | 'turned' | 'ready';

export const GUIDE_TEXT: Record<GuideState, string> = {
  'no-face': 'Position your face in the center.',
  closer: 'Move a little closer.',
  back: 'Move slightly back.',
  light: 'Improve your lighting.',
  glare: 'Reduce the bright light behind you.',
  center: 'Position your face in the center.',
  turned: 'Face the screen.',
  ready: 'Tracking ready.',
};

export interface GuideReading {
  state: GuideState;
  /** Face centre in the (mirrored, user-facing) preview, 0–1. */
  x: number;
  y: number;
  /** Face size relative to the ideal (1 = ideal). */
  size: number;
  distanceCm: number | null;
}

/** Comfortable operating window — deliberately generous so nobody needs a rigid posture. */
export const GUIDE_LIMITS = { nearCm: 32, farCm: 80, minBrightness: 50, maxBrightness: 220, center: 0.22, yawRad: 0.4 };

export function readGuide(frame: TrackingFrame | null): GuideReading {
  const f = frame?.frame;
  if (!frame || !frame.faceDetected || !f) return { state: 'no-face', x: 0.5, y: 0.5, size: 0, distanceCm: null };
  const d = cameraDistanceCm(f);
  const x = 1 - f.faceCenter.x; // mirrored like a selfie view
  const y = f.faceCenter.y;
  const size = d ? Math.min(Math.max(55 / d, 0.3), 2) : 1;
  const L = GUIDE_LIMITS;
  let state: GuideState = 'ready';
  if (!f.left && !f.right) state = 'no-face';
  else if (d !== null && d > L.farCm) state = 'closer';
  else if (d !== null && d < L.nearCm) state = 'back';
  else if (frame.brightness !== null && frame.brightness < L.minBrightness) state = 'light';
  else if (frame.brightness !== null && frame.brightness > L.maxBrightness) state = 'glare';
  else if (Math.abs(f.faceCenter.x - 0.5) > L.center || Math.abs(f.faceCenter.y - 0.5) > L.center + 0.04) state = 'center';
  else if (Math.abs(f.pose.yaw) > L.yawRad) state = 'turned';
  return { state, x, y, size, distanceCm: d };
}

interface Props {
  subscribe: (l: FrameListener) => () => void;
  onChange?: (r: GuideReading) => void;
  compact?: boolean;
}

/** Small visual face-position guide with one actionable message. */
export function FaceGuide({ subscribe, onChange, compact }: Props) {
  const [r, setR] = useState<GuideReading>({ state: 'no-face', x: 0.5, y: 0.5, size: 0, distanceCm: null });
  const last = useRef(0);
  const onChangeRef = useRef(onChange);
  onChangeRef.current = onChange;

  useEffect(
    () =>
      subscribe((frame) => {
        const reading = readGuide(frame);
        onChangeRef.current?.(reading);
        if (frame.t - last.current < 120) return;
        last.current = frame.t;
        setR((prev) =>
          prev.state === reading.state && Math.abs(prev.x - reading.x) < 0.01 && Math.abs(prev.y - reading.y) < 0.01 && Math.abs(prev.size - reading.size) < 0.02
            ? prev
            : reading,
        );
      }),
    [subscribe],
  );

  const ok = r.state === 'ready';
  const w = 120;
  const h = 84;
  const faceR = 15 * (r.size || 1);
  return (
    <div className={`face-guide${compact ? ' face-guide--compact' : ''}`} data-ok={ok} role="status" aria-live="polite">
      <svg viewBox={`0 0 ${w} ${h}`} className="face-guide__frame" aria-hidden="true">
        <rect x="1" y="1" width={w - 2} height={h - 2} rx="12" className="face-guide__border" />
        <ellipse cx={w / 2} cy={h / 2} rx="22" ry="27" className="face-guide__zone" />
        {r.state !== 'no-face' && <ellipse cx={r.x * w} cy={r.y * h} rx={faceR} ry={faceR * 1.22} className="face-guide__face" />}
      </svg>
      <span className="face-guide__text">{GUIDE_TEXT[r.state]}</span>
    </div>
  );
}
