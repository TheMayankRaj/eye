/**
 * Engine comparison (V4 spec §3) — same person, same session, same held-out keys.
 *
 *   1. Engine B (WebGazer, optional) is taught on 9 fit keys (it self-calibrates
 *      from recordScreenPosition); Engine A keeps EyeChat's own calibration.
 *   2. Both are validated on 8 OTHER keys: median prediction per key, error in
 *      px and whether it lands inside the key. The A+B average is evaluated too.
 *   3. The engine with the lower held-out error is recommended; the average is
 *      recommended only if it beats both by ≥ 5 %.
 */
import { useEffect, useRef, useState } from 'react';
import type { LabKey } from '../benchmark/gazeLabAnalysis';
import { ENGINE_INFO, MediaPipeEngine, WebGazerEngine, webgazerInstalled, type GazeEngine } from '../tracking/gazeEngines';
import type { Point2 } from '../utils/gazeEstimator';

interface Props {
  keys: () => LabKey[];
  /** Engine A's latest raw (unfiltered) gaze in CSS px. */
  latestA: () => Point2 | null;
}

const FIT_LABELS = ['Q', 'T', 'P', 'A', 'G', 'L', 'Z', 'B', 'M'];
const VAL_LABELS = ['W', 'U', 'S', 'J', 'X', 'N', 'E', 'O'];
const SETTLE_MS = 450;
const FIT_MS = 1200;
const VAL_MS = 1500;

type Phase = 'idle' | 'starting' | 'fit' | 'validate' | 'done' | 'error';

interface EngineScore {
  name: string;
  meanPx: number;
  hits: number;
  n: number;
}

const med = (v: number[]) => [...v].sort((a, b) => a - b)[v.length >> 1];
const centre = (k: LabKey) => ({ x: k.left + k.width / 2, y: k.top + k.height / 2 });

export function EngineComparison({ keys, latestA }: Props) {
  const [phase, setPhase] = useState<Phase>('idle');
  const [installed, setInstalled] = useState<boolean | null>(null);
  const [step, setStep] = useState<{ label: string; i: number; n: number } | null>(null);
  const [scores, setScores] = useState<EngineScore[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const ringRef = useRef<HTMLDivElement>(null);
  const engineB = useRef<GazeEngine | null>(null);

  useEffect(() => {
    void webgazerInstalled().then(setInstalled);
    return () => engineB.current?.stop();
  }, []);

  const run = async () => {
    setError(null);
    setScores(null);
    const ks = keys();
    const find = (l: string) => ks.find((k) => k.label === l);
    const fit = FIT_LABELS.map(find).filter((k): k is LabKey => !!k);
    const val = VAL_LABELS.map(find).filter((k): k is LabKey => !!k);
    if (fit.length < 9 || val.length < 8) {
      setError('Switch to the QWERTY keyboard first.');
      setPhase('error');
      return;
    }
    const A = new MediaPipeEngine(latestA);
    let B: GazeEngine | null = null;
    setPhase('starting');
    if (installed) {
      try {
        B = new WebGazerEngine();
        await B.start();
        engineB.current = B;
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
        B = null;
      }
    }
    const showRing = (k: LabKey | null) => {
      const el = ringRef.current;
      if (!el) return;
      el.style.display = k ? 'block' : 'none';
      if (k) {
        const c = centre(k);
        el.style.transform = `translate3d(${c.x}px, ${c.y}px, 0)`;
      }
    };
    const wait = (ms: number, each?: (t: number) => void) =>
      new Promise<void>((resolve) => {
        const t0 = performance.now();
        const tick = () => {
          const t = performance.now() - t0;
          each?.(t);
          if (t >= ms) resolve();
          else requestAnimationFrame(tick);
        };
        requestAnimationFrame(tick);
      });

    if (B) {
      setPhase('fit');
      for (const [i, k] of fit.entries()) {
        setStep({ label: k.label, i: i + 1, n: fit.length });
        showRing(k);
        const c = centre(k);
        await wait(FIT_MS, (t) => {
          if (t > SETTLE_MS) B!.addCalibrationPoint(c);
        });
      }
    }
    setPhase('validate');
    const per: Record<'A' | 'B' | 'AB', Array<{ k: LabKey; ps: Point2[] }>> = { A: [], B: [], AB: [] };
    for (const [i, k] of val.entries()) {
      setStep({ label: k.label, i: i + 1, n: val.length });
      showRing(k);
      const a: Point2[] = [];
      const b: Point2[] = [];
      const ab: Point2[] = [];
      await wait(VAL_MS, (t) => {
        if (t < SETTLE_MS) return;
        const pa = A.predict();
        const pb = B?.predict() ?? null;
        if (pa) a.push(pa);
        if (pb) b.push(pb);
        if (pa && pb) ab.push({ x: (pa.x + pb.x) / 2, y: (pa.y + pb.y) / 2 });
      });
      per.A.push({ k, ps: a });
      if (B) {
        per.B.push({ k, ps: b });
        per.AB.push({ k, ps: ab });
      }
    }
    showRing(null);
    B?.stop();
    engineB.current = null;
    const score = (name: string, rows: Array<{ k: LabKey; ps: Point2[] }>): EngineScore | null => {
      const ok = rows.filter((r) => r.ps.length >= 5);
      if (!ok.length) return null;
      let err = 0;
      let hits = 0;
      for (const r of ok) {
        const m = { x: med(r.ps.map((p) => p.x)), y: med(r.ps.map((p) => p.y)) };
        const c = centre(r.k);
        err += Math.hypot(m.x - c.x, m.y - c.y);
        if (m.x >= r.k.left && m.x <= r.k.left + r.k.width && m.y >= r.k.top && m.y <= r.k.top + r.k.height) hits++;
      }
      return { name, meanPx: err / ok.length, hits, n: ok.length };
    };
    setScores([score(ENGINE_INFO.mediapipe.label, per.A), score(ENGINE_INFO.webgazer.label, per.B), score('A + B average', per.AB)].filter((s): s is EngineScore => s !== null));
    setStep(null);
    setPhase('done');
  };

  const best = scores && scores.length ? [...scores].sort((a, b) => a.meanPx - b.meanPx)[0] : null;
  const single = scores?.filter((s) => s.name !== 'A + B average') ?? [];
  const combo = scores?.find((s) => s.name === 'A + B average');
  const comboHelps = combo && single.length === 2 && combo.meanPx < 0.95 * Math.min(...single.map((s) => s.meanPx));

  return (
    <div className="engines">
      <div ref={ringRef} className="engines__ring" aria-hidden="true" />
      <p className="gazelab__note">
        Engine A: {ENGINE_INFO.mediapipe.licence}. Engine B: {installed === null ? 'checking…' : installed ? 'installed locally' : 'not installed (optional, GPL-3.0: npm install --no-save webgazer && npm run setup-webgazer)'}. Engine C:{' '}
        {ENGINE_INFO.appearance.licence}.
      </p>
      {phase !== 'fit' && phase !== 'validate' && phase !== 'starting' && (
        <button type="button" className="button button--small button--primary" onClick={() => void run()}>
          {installed ? 'Compare engines (≈ 25 s)' : 'Validate engine A on held-out keys (≈ 12 s)'}
        </button>
      )}
      {step && (
        <div className="gazelab__prompt" aria-live="assertive">
          {phase === 'fit' ? 'Teaching engine B — look at' : 'Validating — look at'} <strong>{step.label}</strong> <span>{step.i}/{step.n}</span>
        </div>
      )}
      {phase === 'starting' && <p className="gazelab__note">Starting engines…</p>}
      {error && <p className="gazelab__note">{error}</p>}
      {scores && (
        <table className="keytable">
          <thead>
            <tr>
              <th>Engine (held-out keys)</th>
              <th>Mean error</th>
              <th>Keys hit</th>
            </tr>
          </thead>
          <tbody>
            {scores.map((s) => (
              <tr key={s.name} data-hit={s === best}>
                <td>{s.name}</td>
                <td>{Math.round(s.meanPx)} px</td>
                <td>
                  {s.hits}/{s.n}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {scores && single.length === 2 && (
        <p className="gazelab__note">
          Lowest held-out error: <strong>{comboHelps ? 'A + B average' : [...single].sort((a, b) => a.meanPx - b.meanPx)[0].name}</strong>
          {comboHelps ? ' (the combination measured ≥ 5 % better than either engine).' : ' (combining did not measure ≥ 5 % better, so engines are not combined).'}
        </p>
      )}
    </div>
  );
}
