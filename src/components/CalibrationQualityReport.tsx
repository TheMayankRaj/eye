import { ChevronDown, ChevronUp, Keyboard, RotateCcw, Timer } from 'lucide-react';
import { useEffect, useState, type ReactNode } from 'react';
import type { RunnerResult } from '../calibration/calibrationRunner';
import type { KeySize } from '../calibration/calibrationValidator';
import { useGazeTarget } from '../hooks/useGazeTargets';

/** Large dwell-selectable button for overlays (calibration result, corrections). */
export function GazeButton({ id, onSelect, children, primary, small }: { id: string; onSelect: () => void; children: ReactNode; primary?: boolean; small?: boolean }) {
  const ref = useGazeTarget<HTMLButtonElement>(id, onSelect);
  return (
    <button ref={ref} type="button" className={`button button--gaze${small ? '' : ' button--large'}${primary ? ' button--primary' : ''}`} onClick={onSelect}>
      {children}
      <span className="key__ring" aria-hidden="true" />
    </button>
  );
}

const pct = (v: number) => `${Math.round(v * 100)}%`;
const AUTO_CONTINUE_S = 5;

interface Props {
  result: RunnerResult;
  keySize: KeySize;
  onAccept: () => void;
  onRecalibrate: () => void;
  onExtended: (() => void) | null;
  onRecommendation: (r: 'large-keys') => void;
  /** Download this calibration session (features only) for `npm run replay`. */
  onExport?: () => void;
}

/** Calibration summary — every number is measured on independent validation targets. */
export function CalibrationQualityReport({ result, keySize, onAccept, onRecalibrate, onExtended, onRecommendation, onExport }: Props) {
  const { report: r, calibration } = result;
  const [details, setDetails] = useState(false);
  const [countdown, setCountdown] = useState<number | null>(result.validationPassed ? AUTO_CONTINUE_S : null);

  useEffect(() => {
    if (countdown === null || details) return;
    if (countdown <= 0) {
      onAccept();
      return;
    }
    const t = window.setTimeout(() => setCountdown((c) => (c === null ? c : c - 1)), 1000);
    return () => window.clearTimeout(t);
  }, [countdown, details, onAccept]);

  const keyRatio = r.meanErrorPx / Math.max(keySize.w, 1);
  const kb = result.keyboard;
  const headline = kb
    ? kb.verdict.pass
      ? 'Ready to type'
      : 'Keys are not reliable yet'
    : result.validationPassed
      ? 'Ready to type'
      : r.recommendation === 'qwerty'
        ? 'Calibrated'
        : 'Calibrated — larger targets recommended';
  const m = calibration.models.both ?? calibration.models.left ?? calibration.models.right;
  const keyLabel = (id: string) => (id.startsWith('kb-char-') ? String.fromCodePoint(Number(id.slice(8))).toUpperCase() : id.replace(/^kb-/, ''));

  if (kb) {
    const v = kb.verdict;
    const hits = v.keys.filter((k) => k.hit).length;
    return (
      <div className="sheet sheet--result" data-quality={v.pass ? 'good' : 'poor'}>
        <div className="sheet__eyebrow">
          <Timer size={14} aria-hidden /> Calibrated in {(result.durationMs / 1000).toFixed(1)} s · {kb.fitTargets} targets{result.refined ? ' · weak rows refined' : ''}
        </div>
        <h2>{headline}</h2>
        <p className="sheet__text">
          Checked on <strong>{v.keys.length} keys</strong> that were not used for calibration: your gaze landed inside <strong>{hits} of {v.keys.length}</strong>
          {' '}(typical error {Math.round(v.meanErrorPx)} px — horizontal {Math.round(v.medianDxPx)} px, vertical {Math.round(v.medianDyPx)} px; keys are{' '}
          {Math.round(keySize.w)} × {Math.round(keySize.h)} px).
        </p>
        {calibration.engines && (
          <p className="sheet__muted">
            Gaze estimation: <strong>{calibration.engines.chosen === 'appearance' ? 'engine B (appearance model)' : 'engine A (face landmarks)'}</strong>
            {calibration.engines.validationPx ? (
              <>
                {' '}— median error on the {calibration.engines.validationPx.keys} check keys: A{' '}
                {calibration.engines.validationPx.landmark === null ? '—' : `${Math.round(calibration.engines.validationPx.landmark)} px`}
                {calibration.engines.validationPx.appearance !== null ? `, B ${Math.round(calibration.engines.validationPx.appearance)} px` : ', B not measured'}. B is used only
                if it is at least 10 % better there.
              </>
            ) : (
              <>
                {' '}— leave-one-target-out error A {calibration.engines.landmarkPx === null ? '—' : `${Math.round(calibration.engines.landmarkPx)} px`}
                {calibration.engines.appearancePx !== null ? `, B ${Math.round(calibration.engines.appearancePx)} px` : ', B not measured'} (extrapolation to the
                corners, so larger than the error on keys).
              </>
            )}
          </p>
        )}
        {!v.pass && (
          <p className="sheet__muted">
            Gaze missed {v.weak.map(keyLabel).join(', ')}. With this accuracy direct typing would produce wrong letters. Recalibrate first (camera at eye level, even
            front lighting). If it still fails, give the keyboard more height with Larger keys, or use a larger display / sit closer. The keyboard only types
            when the gaze is clearly inside one key — it waits rather than guessing.
          </p>
        )}
        <div className="sheet__actions">
          {v.pass ? (
            <GazeButton id="cal-accept" primary onSelect={onAccept}>
              Start typing{countdown !== null && !details ? ` (${countdown})` : ''}
            </GazeButton>
          ) : (
            <GazeButton id="cal-retry" primary onSelect={onRecalibrate}>
              <RotateCcw size={18} aria-hidden /> Recalibrate
            </GazeButton>
          )}
          {v.pass && (
            <GazeButton id="cal-retry" onSelect={onRecalibrate}>
              <RotateCcw size={18} aria-hidden /> Recalibrate
            </GazeButton>
          )}
          {!v.pass && (
            <GazeButton
              id="cal-large"
              onSelect={() => {
                onRecommendation('large-keys');
                onAccept();
              }}
            >
              <Keyboard size={18} aria-hidden /> Larger keys
            </GazeButton>
          )}
          {!v.pass && (
            <GazeButton id="cal-accept" onSelect={onAccept}>
              Type anyway
            </GazeButton>
          )}
        </div>
        <button type="button" className="text-button sheet__toggle" onClick={() => setDetails((d) => !d)} aria-expanded={details}>
          {details ? <ChevronUp size={14} aria-hidden /> : <ChevronDown size={14} aria-hidden />} Measurement details
        </button>
        {onExport && (
          <button type="button" className="text-button sheet__toggle" onClick={onExport} title="Eye-feature numbers per frame (no images). For npm run replay.">
            Export calibration recording (JSON, no images)
          </button>
        )}
        {details && (
          <div className="sheet__details">
            <table className="keytable">
              <thead>
                <tr>
                  <th>Key</th>
                  <th>Δx px</th>
                  <th>Δy px</th>
                  <th>Spread px</th>
                  <th>Result</th>
                </tr>
              </thead>
              <tbody>
                {v.keys.map((k) => (
                  <tr key={k.id} data-hit={k.hit}>
                    <td>{keyLabel(k.id)}</td>
                    <td>{Math.round(k.dxPx)}</td>
                    <td>{Math.round(k.dyPx)}</td>
                    <td>{Math.round(k.spreadPx)}</td>
                    <td>{k.safe ? 'centre' : k.hit ? 'edge' : 'missed'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="sheet__muted">
              Model: {m ? `${m.kind}${m.geo ? ` (eye gain ${m.geo.k.toFixed(1)}/${m.geo.kv.toFixed(1)})` : ''}` : '—'} · head compensation{' '}
              {kb.headCompensation ? 'on' : 'off (it did not reduce cross-validated error)'} · keyboard correction{' '}
              {kb.regional.kind === 'none'
                ? 'not applied (did not improve held-out keys)'
                : `${kb.regional.kind}, held-out error ${Math.round(kb.regional.looBeforePx)} → ${Math.round(kb.regional.looAfterPx)} px`}
              .{kb.regional.kind !== 'none' ? ' The figures above are leave-one-key-out.' : ''}
            </p>
            {onExtended && (
              <button type="button" className="text-button" onClick={onExtended}>
                Run the extended calibration instead (≈ 2 min, learns more head movement)
              </button>
            )}
          </div>
        )}
        <p className="sheet__fine">Webcam eye tracking is approximate. Buttons here can be selected with your gaze.</p>
      </div>
    );
  }

  return (
    <div className="sheet sheet--result" data-quality={r.quality}>
      <div className="sheet__eyebrow">
        <Timer size={14} aria-hidden /> Calibrated in {(result.durationMs / 1000).toFixed(1)} s{result.refined ? ' · weak regions refined' : ''}
      </div>
      <h2>{headline}</h2>
      <p className="sheet__text">
        Typical error <strong>{Math.round(r.meanErrorPx)} px</strong> ({keyRatio.toFixed(2)} × key width) · key hit rate <strong>{pct(r.hitRate)}</strong>
      </p>
      {r.recommendation !== 'qwerty' && (
        <p className="sheet__muted">
          {r.recommendation === 'large-keys'
            ? 'Accuracy is closer to a large key than a normal key. Larger keys will make typing more reliable.'
            : 'The gaze error is larger than a key on this screen. A larger display (or sitting closer), the camera at eye level and even lighting are recommended.'}
        </p>
      )}

      <div className="sheet__actions">
        <GazeButton id="cal-accept" primary onSelect={onAccept}>
          Start typing{countdown !== null && !details ? ` (${countdown})` : ''}
        </GazeButton>
        {r.recommendation === 'large-keys' && (
          <GazeButton id="cal-large" onSelect={() => onRecommendation('large-keys')}>
            <Keyboard size={18} aria-hidden /> Use larger keys
          </GazeButton>
        )}
        <GazeButton id="cal-retry" onSelect={onRecalibrate}>
          <RotateCcw size={18} aria-hidden /> Recalibrate
        </GazeButton>
      </div>

      <button type="button" className="text-button sheet__toggle" onClick={() => setDetails((d) => !d)} aria-expanded={details}>
        {details ? <ChevronUp size={14} aria-hidden /> : <ChevronDown size={14} aria-hidden />} Measurement details
      </button>
      {details && (
        <div className="sheet__details">
          <dl className="metrics">
            <div><dt>Mean error</dt><dd>{Math.round(r.meanErrorPx)} px</dd></div>
            <div><dt>Median error</dt><dd>{Math.round(r.medianErrorPx)} px</dd></div>
            <div><dt>90th percentile</dt><dd>{Math.round(r.p90ErrorPx)} px</dd></div>
            <div><dt>Normalised</dt><dd>{r.normalizedErrorPct.toFixed(1)}% diag</dd></div>
            <div><dt>Fixation jitter</dt><dd>{Math.round(r.stabilityPx)} px RMS</dd></div>
            <div><dt>Large-key hit rate</dt><dd>{pct(r.hitRateLarge)}</dd></div>
            <div><dt>Validation samples</dt><dd>{r.samples}</dd></div>
            <div><dt>Targets fitted</dt><dd>{calibration.targetCount}</dd></div>
          </dl>
          <svg className="quality__map" viewBox="0 0 160 100" role="img" aria-label="Validation targets and mean estimated gaze positions">
            <rect x="0.5" y="0.5" width="159" height="99" rx="6" />
            {r.perTarget.map((p, i) => {
              const tx = p.target.x * 160;
              const ty = p.target.y * 100;
              const px = Math.min(Math.max(tx + (p.bias.x * 160) / Math.max(calibration.viewport.width, 1), 0), 160);
              const py = Math.min(Math.max(ty + (p.bias.y * 100) / Math.max(calibration.viewport.height, 1), 0), 100);
              return (
                <g key={i} data-problem={p.problem || undefined}>
                  <line x1={tx} y1={ty} x2={px} y2={py} />
                  <circle className="t" cx={tx} cy={ty} r="3" />
                  <circle className="e" cx={px} cy={py} r="2.2" />
                </g>
              );
            })}
          </svg>
          <p className="sheet__muted">
            Model: {m ? `${m.kind}${m.geo ? ` (eye gain ${m.geo.k.toFixed(1)}/${m.geo.kv.toFixed(1)})` : ''}, cross-validated error ${(m.cvError * 100).toFixed(1)}% of the diagonal` : '—'} · head pose
            from {calibration.poseSource} · {calibration.mode} calibration.
          </p>
          {r.problems.length > 0 && (
            <ul className="sheet__list">
              {r.problems.map((p) => (
                <li key={p}>{p}</li>
              ))}
            </ul>
          )}
          {onExtended && (
            <button type="button" className="text-button" onClick={onExtended}>
              Run the extended calibration instead (≈ 2 min, learns more head movement)
            </button>
          )}
        </div>
      )}
      <p className="sheet__fine">Webcam eye tracking is approximate. Buttons here can be selected with your gaze.</p>
    </div>
  );
}
