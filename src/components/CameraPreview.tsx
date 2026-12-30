import { Camera, ChevronDown, ChevronUp, VideoOff } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import type { EyeFeatures } from '../tracking/eyeFeatureExtractor';
import type { FrameListener, TrackingFrame } from '../tracking/eyeTracker';
import type { CameraStatus } from '../hooks/useWebcam';
import { LEFT_EYE, RIGHT_EYE, type Landmark } from '../utils/gazeEstimator';

const RIGHT_EYE_OUTLINE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246];
const LEFT_EYE_OUTLINE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398];

interface Props {
  stream: MediaStream | null;
  cameraStatus: CameraStatus;
  collapsed: boolean;
  onToggle: () => void;
  onStart: () => void;
  onStop: () => void;
  debug: boolean;
  overlayGaze: boolean;
  overlayHeadAxes: boolean;
  subscribe: (l: FrameListener) => () => void;
  statusText: string;
}

interface OverlayOpts {
  gaze: boolean;
  axes: boolean;
}

function drawOverlay(ctx: CanvasRenderingContext2D, frame: TrackingFrame, opts: OverlayOpts) {
  const { width: w, height: h } = ctx.canvas;
  ctx.clearRect(0, 0, w, h);
  const lm = frame.landmarks;
  if (!lm) return;
  const P = (l: Landmark) => [l.x * w, l.y * h] as const;

  ctx.fillStyle = 'rgba(164, 232, 193, 0.35)';
  for (let i = 0; i < 468; i += 2) {
    const [x, y] = P(lm[i]);
    ctx.fillRect(x - 0.75, y - 0.75, 1.5, 1.5);
  }

  ctx.strokeStyle = '#A4E8C1';
  ctx.lineWidth = 1.25;
  for (const outline of [RIGHT_EYE_OUTLINE, LEFT_EYE_OUTLINE]) {
    ctx.beginPath();
    outline.forEach((idx, i) => {
      const [x, y] = P(lm[idx]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.closePath();
    ctx.stroke();
  }

  for (const eye of [RIGHT_EYE, LEFT_EYE]) {
    const [cx, cy] = P(lm[eye.iris[0]]);
    const [ex, ey] = P(lm[eye.iris[1]]);
    const r = Math.max(Math.hypot(ex - cx, ey - cy), 2);
    ctx.strokeStyle = '#F2C879';
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillStyle = '#F2C879';
    ctx.fillRect(cx - 1.5, cy - 1.5, 3, 3);
    ctx.fillStyle = '#F5F5F7';
    for (const c of [eye.cornerA, eye.cornerB]) {
      const [x, y] = P(lm[c]);
      ctx.beginPath();
      ctx.arc(x, y, 2.2, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  const ff = frame.frame;
  if (opts.gaze && ff) {
    // Approximate eye-in-head direction (head-stabilised iris offset), drawn from each iris.
    const roll = ff.pose.roll;
    for (const e of [ff.left, ff.right]) {
      if (!e) continue;
      const dx = (e.h - 0.5) * e.widthPx * 4;
      const dy = e.v * e.widthPx * 4;
      const rx = dx * Math.cos(-roll) - dy * Math.sin(-roll);
      const ry = dx * Math.sin(-roll) + dy * Math.cos(-roll);
      const x0 = e.irisImage.x * w;
      const y0 = e.irisImage.y * h;
      ctx.strokeStyle = '#F2C879';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x0 + rx * (w / frame.videoWidth), y0 + ry * (h / frame.videoHeight));
      ctx.stroke();
    }
  }
  if (opts.axes && ff) {
    const R = ff.pose.R;
    const [nx, ny] = P(lm[1]);
    const L = w * 0.09;
    const axes: Array<[number, number, string]> = [
      [R[0], R[3], '#F2C879'], // head x
      [R[1], R[4], '#A4E8C1'], // head y (up)
      [R[2], R[5], '#F5F5F7'], // head z (forward)
    ];
    ctx.lineWidth = 2.5;
    for (const [ax, ay, color] of axes) {
      ctx.strokeStyle = color;
      ctx.beginPath();
      ctx.moveTo(nx, ny);
      ctx.lineTo(nx + ax * L, ny - ay * L);
      ctx.stroke();
    }
  }
}

/** Collapsible, mirrored camera preview with optional landmark overlay. */
export function CameraPreview({ stream, cameraStatus, collapsed, onToggle, onStart, onStop, debug, overlayGaze, overlayHeadAxes, subscribe, statusText }: Props) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [aspect, setAspect] = useState(4 / 3);
  const [readout, setReadout] = useState<string>('');

  useEffect(() => {
    const v = videoRef.current;
    if (!v) return;
    v.srcObject = stream;
    if (stream) v.play().catch(() => undefined);
    const onMeta = () => v.videoWidth && setAspect(v.videoWidth / v.videoHeight);
    v.addEventListener('loadedmetadata', onMeta);
    return () => v.removeEventListener('loadedmetadata', onMeta);
  }, [stream, collapsed]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!debug || collapsed || !canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    let lastReadout = 0;
    const unsub = subscribe((frame) => {
      if (canvas.width !== frame.videoWidth) {
        canvas.width = frame.videoWidth;
        canvas.height = frame.videoHeight;
      }
      drawOverlay(ctx, frame, { gaze: overlayGaze, axes: overlayHeadAxes });
      if (frame.t - lastReadout > 250) {
        lastReadout = frame.t;
        const f = frame.frame;
        const eye = (e: EyeFeatures | null) =>
          e ? `h ${e.h.toFixed(3)} v ${e.v.toFixed(3)} o ${e.openness.toFixed(2)}` : '—';
        setReadout(
          f
            ? `L ${eye(f.left)} · R ${eye(f.right)} · ${frame.videoWidth}×${frame.videoHeight} · ${frame.fps} fps · ${frame.inferenceMs.toFixed(1)} ms`
            : frame.faceDetected
              ? 'eyes not resolved'
              : 'no face',
        );
      }
    });
    return () => {
      unsub();
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      setReadout('');
    };
  }, [debug, collapsed, subscribe, overlayGaze, overlayHeadAxes]);

  const on = cameraStatus === 'on';

  return (
    <section className={`panel camera${collapsed ? ' camera--collapsed' : ''}`} aria-label="Camera preview">
      <div className="panel__label">
        <button type="button" className="camera__toggle" onClick={onToggle} aria-expanded={!collapsed}>
          <span className="rec-dot" data-on={on} aria-hidden="true" />
          <span>{on ? 'Camera active' : 'Camera off'}</span>
          {collapsed ? <ChevronDown size={14} aria-hidden /> : <ChevronUp size={14} aria-hidden />}
        </button>
        <button
          type="button"
          className="button button--small"
          onClick={on ? onStop : onStart}
          disabled={cameraStatus === 'starting'}
        >
          {on ? <VideoOff size={14} aria-hidden /> : <Camera size={14} aria-hidden />}
          <span>{on ? 'Stop' : cameraStatus === 'starting' ? 'Starting…' : 'Start camera'}</span>
        </button>
      </div>
      {!collapsed && (
        <div className="camera__frame" style={{ aspectRatio: String(aspect) }}>
          <video ref={videoRef} className="camera__video" muted playsInline autoPlay />
          <canvas ref={canvasRef} className="camera__overlay" aria-hidden="true" />
          {!on && <div className="camera__empty">Camera is off. Video is processed locally and never uploaded.</div>}
          {on && <div className="camera__status">{statusText}</div>}
        </div>
      )}
      {!collapsed && debug && readout && <div className="camera__readout">{readout}</div>}
    </section>
  );
}
