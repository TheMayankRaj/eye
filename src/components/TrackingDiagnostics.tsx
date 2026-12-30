import { Activity, ChevronDown, ChevronUp } from 'lucide-react';
import { useEffect, useState, type MutableRefObject } from 'react';
import type { GazeCalibration } from '../calibration/calibrationEngine';
import type { QualityReport } from '../calibration/calibrationValidator';
import type { SelectionDebug } from '../hooks/useDwellSelection';
import type { TrackingFrame } from '../tracking/eyeTracker';
import type { GazePipeline, GazeSample, PostureChange } from '../tracking/gazePipeline';
import { RAD2DEG } from '../tracking/headPoseEstimator';

interface Props {
  /** Engine B (appearance model) load status. */
  appearanceStatus?: string;
  gazeRef: MutableRefObject<GazeSample | null>;
  frameRef: MutableRefObject<TrackingFrame | null>;
  debugRef: MutableRefObject<SelectionDebug | null>;
  calibration: GazeCalibration | null;
  report: QualityReport | null;
  engine: string;
  pipelineRef: MutableRefObject<GazePipeline>;
  postureRef: MutableRefObject<PostureChange | null>;
}

interface Snapshot {
  g: GazeSample | null;
  f: TrackingFrame | null;
  d: SelectionDebug | null;
  latency: number;
  blinks: { blinks: number; extended: number };
  noise: number;
  posture: PostureChange | null;
}

const n = (v: number | undefined | null, digits = 0) => (v === undefined || v === null || !Number.isFinite(v) ? '—' : v.toFixed(digits));
const pt = (p: { x: number; y: number } | null | undefined) => (p ? `${Math.round(p.x)}, ${Math.round(p.y)}` : '—');

/** Developer diagnostics: live, measured values only (refreshed 5×/s). */
export function TrackingDiagnostics({ gazeRef, frameRef, debugRef, calibration, report, engine, pipelineRef, postureRef, appearanceStatus = 'off' }: Props) {
  const [open, setOpen] = useState(true);
  const [snap, setSnap] = useState<Snapshot>({ g: null, f: null, d: null, latency: 0, blinks: { blinks: 0, extended: 0 }, noise: 0, posture: null });

  useEffect(() => {
    const id = window.setInterval(() => {
      const g = gazeRef.current;
      setSnap({
        g,
        f: frameRef.current,
        d: debugRef.current,
        latency: g ? performance.now() - g.captureT : 0,
        blinks: pipelineRef.current.blinkStats,
        noise: pipelineRef.current.noiseEstimatePx,
        posture: postureRef.current,
      });
    }, 200);
    return () => window.clearInterval(id);
  }, [gazeRef, frameRef, debugRef, pipelineRef, postureRef]);

  const { g, f, d } = snap;
  const pose = g?.pose;
  const rows: Array<[string, string]> = [
    ['Engine', engine],
    ['Status', g?.status ?? 'off'],
    ['Processing FPS', n(f?.fps)],
    ['Inference', `${n(f?.inferenceMs, 1)} ms`],
    ['Engine B (appearance)', f?.appearanceMs != null ? `${n(f.appearanceMs, 1)} ms / frame` : appearanceStatus],
    ['Capture→cursor', d?.latencyMs != null ? `${n(d.latencyMs)} ms (smoothed)` : '—'],
    ['Capture→now', `${n(snap.latency)} ms`],
    ['Raw gaze', pt(g?.raw)],
    ['Filtered gaze', pt(g?.point)],
    ['Left eye', g?.eyes.left ? `${n(g.eyes.left.confidence * 100)}%${g.eyes.left.reasons[0] ? ` · ${g.eyes.left.reasons[0]}` : ''}` : '—'],
    ['Right eye', g?.eyes.right ? `${n(g.eyes.right.confidence * 100)}%${g.eyes.right.reasons[0] ? ` · ${g.eyes.right.reasons[0]}` : ''}` : '—'],
    ['Confidence', g ? `${n(g.confidence * 100)}% (${g.used})` : '—'],
    ['Blink guard', `${g?.blink ?? '—'} · lids ${g?.lidRatio != null ? n(g.lidRatio * 100) + '%' : '—'} · ${snap.blinks.blinks} blinks / ${snap.blinks.extended} long`],
    ['Filter noise est.', `${n(snap.noise, 1)} px`],
    ['Yaw / pitch / roll', pose ? `${n(pose.yaw * RAD2DEG, 1)}° / ${n(pose.pitch * RAD2DEG, 1)}° / ${n(pose.roll * RAD2DEG, 1)}°` : '—'],
    ['Translation', pose ? `${n(pose.tx, 1)}, ${n(pose.ty, 1)}, ${n(pose.tz, 1)} ${pose.source === 'matrix' ? 'cm' : '(rel)'}` : '—'],
    ['Pose source', pose?.source ?? '—'],
    ['Out of range', g?.outOfRange ?? 'no'],
    [
      'Posture vs calib.',
      snap.posture
        ? `${n(snap.posture.delta.yawDeg, 1)}°/${n(snap.posture.delta.pitchDeg, 1)}° · ${n(snap.posture.delta.txCm, 1)}/${n(snap.posture.delta.tzCm, 1)} cm${snap.posture.moved ? ' · moved' : ''}`
        : '—',
    ],
    ['Eye movement', d?.phase ?? g?.fixation.state ?? '—'],
    ['Fixation', `${n(d?.fixationMs ?? g?.fixation.durationMs)} ms · ${n(g?.fixation.dispersionPx)} px`],
    ['Candidate key', d ? `${d.candidateId ?? (d.ambiguous ? 'ambiguous' : '—')}` : '—'],
    ['Dwell', d ? `${n(d.progress * 100)}% · ${d.state} · ${n(d.requiredMs)} ms` : '—'],
    ['Calibration', calibration ? `${calibration.mode}${report ? ` · ${Math.round(report.meanErrorPx)} px mean` : ''}` : 'none'],
    ['Correction', calibration ? `${n(calibration.offset.x * window.innerWidth)}, ${n(calibration.offset.y * window.innerHeight)} px · scale ${n(calibration.scale?.x ?? 1, 2)}/${n(calibration.scale?.y ?? 1, 2)}` : '—'],
    ['Calibration time', calibration?.durationMs ? `${n(calibration.durationMs / 1000, 1)} s · ${calibration.targetCount} targets` : '—'],
  ];

  return (
    <aside className="diagnostics" aria-label="Tracking diagnostics">
      <button type="button" className="diagnostics__head" onClick={() => setOpen((o) => !o)} aria-expanded={open}>
        <Activity size={14} aria-hidden /> Diagnostics {open ? <ChevronDown size={14} aria-hidden /> : <ChevronUp size={14} aria-hidden />}
      </button>
      {open && (
        <dl className="diagnostics__grid">
          {rows.map(([k, v]) => (
            <div key={k}>
              <dt>{k}</dt>
              <dd>{v}</dd>
            </div>
          ))}
        </dl>
      )}
    </aside>
  );
}
