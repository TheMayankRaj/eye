import { ChevronDown, ChevronUp, Crosshair, LocateFixed, RotateCcw, ShieldCheck, Trash, Volume2, X } from 'lucide-react';
import { useEffect, useRef, useState, type ReactNode } from 'react';
import { useGazeTarget } from '../hooks/useGazeTargets';
import type { SpeechApi } from '../hooks/useSpeech';
import { DWELL_MAX_MS, DWELL_MIN_MS } from '../utils/dwell';
import type { Settings } from '../utils/settings';

interface Props {
  settings: Settings;
  update: <K extends keyof Settings>(key: K, value: Settings[K]) => void;
  reset: () => void;
  speech: SpeechApi;
  onClose: () => void;
  onRecalibrate: () => void;
  canCalibrate: boolean;
  calibrationSummary: string;
  onAdjust: () => void;
  canAdjust: boolean;
  onForgetWords: () => void;
  onForgetCalibration: () => void;
}

function Segmented<T extends string>({ label, value, options, onChange }: { label: string; value: T; options: Array<[T, string]>; onChange: (v: T) => void }) {
  return (
    <div className="field">
      <span className="field__row">
        <span>{label}</span>
      </span>
      <div className="segmented" role="radiogroup" aria-label={label}>
        {options.map(([v, l]) => (
          <button key={v} type="button" role="radio" aria-checked={value === v} onClick={() => onChange(v)}>
            {l}
          </button>
        ))}
      </div>
    </div>
  );
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="settings__section">
      <h3>{title}</h3>
      {children}
    </section>
  );
}

function Slider(props: { label: string; value: number; min: number; max: number; step: number; format: (v: number) => string; onChange: (v: number) => void; hint?: string }) {
  return (
    <label className="field">
      <span className="field__row">
        <span>
          {props.label}
          {props.hint && <small>{props.hint}</small>}
        </span>
        <output>{props.format(props.value)}</output>
      </span>
      <input type="range" min={props.min} max={props.max} step={props.step} value={props.value} onChange={(e) => props.onChange(Number(e.target.value))} />
    </label>
  );
}

function Toggle({ label, checked, onChange, hint }: { label: string; checked: boolean; onChange: (v: boolean) => void; hint?: string }) {
  return (
    <label className="toggle">
      <span>
        {label}
        {hint && <small>{hint}</small>}
      </span>
      <input type="checkbox" role="switch" checked={checked} onChange={(e) => onChange(e.target.checked)} />
    </label>
  );
}

function GazeClose({ onClose }: { onClose: () => void }) {
  const ref = useGazeTarget<HTMLButtonElement>('settings-close', onClose);
  return (
    <button ref={ref} type="button" className="header-action" onClick={onClose} aria-label="Close settings">
      <X size={18} aria-hidden /> <span>Close</span>
      <span className="key__ring" aria-hidden="true" />
    </button>
  );
}

const ms = (v: number) => `${v} ms`;

/** Settings drawer — primarily for mouse/keyboard (e.g. a carer); Close also works by gaze. */
export function SettingsPanel({ settings: s, update, reset, speech, onClose, onRecalibrate, canCalibrate, calibrationSummary, onAdjust, canAdjust, onForgetWords, onForgetCalibration }: Props) {
  const panelRef = useRef<HTMLElement>(null);
  const [advanced, setAdvanced] = useState(false);
  useEffect(() => panelRef.current?.focus(), []);

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <aside ref={panelRef} tabIndex={-1} className="drawer" role="dialog" aria-modal="true" aria-label="Settings" onClick={(e) => e.stopPropagation()}>
        <div className="drawer__head">
          <h2>Settings</h2>
          <GazeClose onClose={onClose} />
        </div>

        <div className="drawer__body">
          <Section title="Typing">
            <Toggle label="Snap to Item" hint="The pointer settles on the key you are most likely looking at" checked={s.snapping} onChange={(v) => update('snapping', v)} />
            <Toggle label="Adaptive dwell time" hint="Faster when tracking is steady, slower when uncertain" checked={s.adaptiveDwell} onChange={(v) => update('adaptiveDwell', v)} />
            {s.adaptiveDwell ? (
              <>
                <Slider label="Steady gaze" value={s.dwellFastMs} min={400} max={1200} step={50} format={ms} onChange={(v) => update('dwellFastMs', v)} />
                <Slider label="Normal" value={s.dwellNormalMs} min={600} max={1600} step={50} format={ms} onChange={(v) => update('dwellNormalMs', v)} />
                <Slider label="Uncertain" value={s.dwellSlowMs} min={900} max={2500} step={50} format={ms} onChange={(v) => update('dwellSlowMs', v)} />
              </>
            ) : (
              <Slider label="Dwell time" value={s.dwellMs} min={DWELL_MIN_MS} max={DWELL_MAX_MS} step={50} format={ms} onChange={(v) => update('dwellMs', v)} />
            )}
            <Toggle label="Repeat letters by holding gaze (V3 only)" hint="V4 always requires looking away and back to type a letter again, so a long look never types extra letters" checked={s.allowRepeat} onChange={(v) => update('allowRepeat', v)} />
            <Toggle label="Selection sound" checked={s.selectionSound} onChange={(v) => update('selectionSound', v)} />
            <Toggle label="Word suggestions" checked={s.wordPrediction} onChange={(v) => update('wordPrediction', v)} />
            <Toggle label="Learn my words" hint="Stored only in this browser" checked={s.learnWords} onChange={(v) => update('learnWords', v)} />
            <Toggle label="Roman Hindi / Hinglish words" checked={s.hinglish} onChange={(v) => update('hinglish', v)} />
            <Toggle label="Quick phrases" checked={s.showQuickPhrases} onChange={(v) => update('showQuickPhrases', v)} />
            <button type="button" className="button button--small" onClick={onForgetWords}>
              <Trash size={15} aria-hidden /> Forget learned words
            </button>
          </Section>

          <Section title="Pointer">
            <Segmented label="Visibility" value={s.pointerMode} options={[['auto-hide', 'Auto-hide'], ['visible', 'Always'], ['hidden', 'Hidden']]} onChange={(v) => update('pointerMode', v)} />
            <Segmented label="Color" value={s.pointerColor} options={[['mint', 'Mint'], ['white', 'White'], ['amber', 'Amber'], ['blue', 'Blue']]} onChange={(v) => update('pointerColor', v)} />
            <Slider label="Size" value={s.cursorSize} min={16} max={96} step={4} format={(v) => `${v} px`} onChange={(v) => update('cursorSize', v)} />
          </Section>

          <Section title="Display">
            <Slider label="Keyboard size" value={s.keyboardScale} min={0.8} max={1.5} step={0.05} format={(v) => `${Math.round(v * 100)}%`} onChange={(v) => update('keyboardScale', v)} />
            <Toggle label="Larger keys" hint="Gives the full keyboard about 70 % of the screen height instead of 64 %" checked={s.largeKeys} onChange={(v) => update('largeKeys', v)} />
            <Toggle label="High contrast" checked={s.highContrast} onChange={(v) => update('highContrast', v)} />
            <Toggle label="Reduce motion" hint="Also follows your system setting" checked={s.reducedMotion} onChange={(v) => update('reducedMotion', v)} />
          </Section>

          <Section title="Eye tracking">
            <p className="settings__note">{calibrationSummary}</p>
            <div className="settings__buttons">
              <button type="button" className="button button--small" onClick={onAdjust} disabled={!canAdjust}>
                <LocateFixed size={15} aria-hidden /> Quick adjust (≈ 2 s)
              </button>
              <button type="button" className="button button--small" onClick={onRecalibrate} disabled={!canCalibrate}>
                <Crosshair size={15} aria-hidden /> Calibrate
              </button>
            </div>
            <Segmented label="Calibration" value={s.calibrationMode} options={[['keyboard', 'Keyboard (≈ 11–16 s)'], ['fast', 'Fast (≈ 8 s)'], ['precision', 'Extended (≈ 2 min)']]} onChange={(v) => update('calibrationMode', v)} />
            <Toggle label="Remember calibration" hint="Reused only after a quick check confirms it still fits" checked={s.rememberCalibration} onChange={(v) => update('rememberCalibration', v)} />
            <button type="button" className="button button--small" onClick={onForgetCalibration}>
              <Trash size={15} aria-hidden /> Forget saved calibration
            </button>
            <Slider
              label="Blink tolerance"
              hint="Closures shorter than this are treated as natural blinks"
              value={s.blinkGraceMs}
              min={150}
              max={700}
              step={25}
              format={ms}
              onChange={(v) => update('blinkGraceMs', v)}
            />
            <Segmented label="Input" value={s.mode} options={[['eye', 'Eye tracking'], ['mouse', 'Mouse simulation']]} onChange={(v) => update('mode', v)} />
          </Section>

          <Section title="Speech">
            {speech.supported ? (
              <>
                <label className="field">
                  <span className="field__row">
                    <span>Voice</span>
                  </span>
                  <select value={s.ttsVoiceURI} onChange={(e) => update('ttsVoiceURI', e.target.value)}>
                    <option value="">System default</option>
                    {speech.voices.map((v) => (
                      <option key={v.voiceURI} value={v.voiceURI}>
                        {v.name} ({v.lang})
                      </option>
                    ))}
                  </select>
                </label>
                <Slider label="Rate" value={s.ttsRate} min={0.5} max={2} step={0.1} format={(v) => `${v.toFixed(1)}×`} onChange={(v) => update('ttsRate', v)} />
                <Toggle label="Speak quick phrases immediately" checked={s.speakPhrases} onChange={(v) => update('speakPhrases', v)} />
                <button type="button" className="button button--small" onClick={() => speech.speak('This is how EyeChat sounds.')}>
                  <Volume2 size={15} aria-hidden /> Test voice
                </button>
              </>
            ) : (
              <p className="settings__note">Text-to-speech is not supported in this browser.</p>
            )}
          </Section>

          <button type="button" className="text-button settings__advanced" onClick={() => setAdvanced((a) => !a)} aria-expanded={advanced}>
            {advanced ? <ChevronUp size={14} aria-hidden /> : <ChevronDown size={14} aria-hidden />} Advanced
          </button>
          {advanced && (
            <Section title="Advanced tracking">
              <Segmented
                label="Gaze estimation"
                value={s.gazeEngine}
                options={[['auto', 'Auto (A or B, measured)'], ['landmarks', 'Landmarks only (A)']]}
                onChange={(v) => update('gazeEngine', v)}
              />
              <Segmented label="Tracking engine" value={s.engine} options={[['v5', 'V5'], ['v4', 'V4'], ['v3', 'V3'], ['v2', 'V2'], ['legacy', 'V1']]} onChange={(v) => update('engine', v)} />
              <Segmented label="Gaze filter" value={s.filter} options={[['kalman', 'Adaptive Kalman'], ['one-euro', 'One Euro'], ['ema', 'EMA']]} onChange={(v) => update('filter', v)} />
              {s.filter === 'kalman' && (
                <Slider label="Expected gaze noise" hint="Starting value; the filter adapts it online" value={s.kalmanNoisePx} min={5} max={60} step={1} format={(v) => `${v} px`} onChange={(v) => update('kalmanNoisePx', v)} />
              )}
              {s.filter === 'one-euro' && (
                <>
                  <Slider label="Min cutoff" value={s.oneEuroMinCutoff} min={0.1} max={3} step={0.05} format={(v) => `${v.toFixed(2)} Hz`} onChange={(v) => update('oneEuroMinCutoff', v)} />
                  <Slider label="Beta" value={s.oneEuroBeta} min={0} max={0.02} step={0.0005} format={(v) => v.toFixed(4)} onChange={(v) => update('oneEuroBeta', v)} />
                </>
              )}
              {s.filter === 'ema' && (
                <Slider label="EMA smoothing" value={s.smoothing} min={0} max={0.95} step={0.05} format={(v) => `${Math.round(v * 100)}%`} onChange={(v) => update('smoothing', v)} />
              )}
              <Slider label="Minimum confidence to select" value={s.minConfidence} min={0.2} max={0.8} step={0.05} format={(v) => `${Math.round(v * 100)}%`} onChange={(v) => update('minConfidence', v)} />
              <Slider label="Saccade velocity" value={s.saccadeVelocity} min={0.3} max={2} step={0.05} format={(v) => `${v.toFixed(2)} diag/s`} onChange={(v) => update('saccadeVelocity', v)} />
              <Slider label="Fixation dispersion" value={s.fixationDispersion} min={0.015} max={0.12} step={0.005} format={(v) => `${(v * 100).toFixed(1)}% diag`} onChange={(v) => update('fixationDispersion', v)} />
              <Slider label="Minimum fixation" value={s.minFixationMs} min={60} max={300} step={10} format={ms} onChange={(v) => update('minFixationMs', v)} />
              <Segmented label="Camera resolution" value={s.cameraResolution} options={[['1280x720', '1280 × 720'], ['640x480', '640 × 480']]} onChange={(v) => update('cameraResolution', v)} />
              <Toggle label="Developer tools" hint="Diagnostics panel and the accuracy benchmark (in the More menu)" checked={s.devMode} onChange={(v) => update('devMode', v)} />
              {s.devMode && (
                <>
                  <Toggle label="Landmark overlay in camera preview" checked={s.debugOverlay} onChange={(v) => update('debugOverlay', v)} />
                  <Toggle
                    label="Show gaze hitboxes"
                    hint="Outlines the exact rectangle each key is selected by (the same getBoundingClientRect the gaze uses)"
                    checked={s.showHitboxes}
                    onChange={(v) => update('showHitboxes', v)}
                  />
                  <Toggle label="Gaze vector overlay" checked={s.overlayGaze} onChange={(v) => update('overlayGaze', v)} />
                  <Toggle label="Head pose axes overlay" checked={s.overlayHeadAxes} onChange={(v) => update('overlayHeadAxes', v)} />
                </>
              )}
            </Section>
          )}

          <Section title="Privacy">
            <p className="settings__note">
              <ShieldCheck size={14} aria-hidden /> Camera frames are processed on this device and are never recorded or uploaded. Preferences, learned words and the
              calibration are stored only in this browser.
            </p>
            <p className="settings__note">EyeChat is an experimental accessibility prototype, not a clinically validated assistive device.</p>
          </Section>

          <button type="button" className="button button--small" onClick={reset}>
            <RotateCcw size={15} aria-hidden /> Reset preferences
          </button>
        </div>
      </aside>
    </div>
  );
}
