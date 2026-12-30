import { Activity, Camera, Crosshair, Ellipsis, Eye, FlaskConical, Glasses, LocateFixed, Maximize, Minimize, MousePointer2, Pause, Play, Settings } from 'lucide-react';
import { useEffect, useRef, useState, type ReactNode } from 'react';
import { useGazeTarget } from '../hooks/useGazeTargets';
import type { InteractionMode } from '../utils/settings';

export type StatusTone = 'ok' | 'warn' | 'off' | 'error';

function HeaderAction({
  id,
  label,
  icon,
  onSelect,
  disabled,
  pauseSafe,
  active,
  showLabel = true,
}: {
  id: string;
  label: string;
  icon: ReactNode;
  onSelect: () => void;
  disabled?: boolean;
  pauseSafe?: boolean;
  active?: boolean;
  showLabel?: boolean;
}) {
  const ref = useGazeTarget<HTMLButtonElement>(id, () => !disabled && onSelect(), 1.15, { pauseSafe });
  return (
    <button
      ref={ref}
      type="button"
      className="header-action"
      data-active={active || undefined}
      aria-disabled={disabled || undefined}
      aria-label={label}
      title={label}
      onClick={() => !disabled && onSelect()}
    >
      {icon}
      {showLabel && <span>{label}</span>}
      <span className="key__ring" aria-hidden="true" />
    </button>
  );
}

function MenuItem({ id, icon, label, onSelect, disabled, checked }: { id: string; icon: ReactNode; label: string; onSelect: () => void; disabled?: boolean; checked?: boolean }) {
  const ref = useGazeTarget<HTMLButtonElement>(id, () => !disabled && onSelect());
  return (
    <button ref={ref} type="button" role="menuitem" className="menu__item" aria-disabled={disabled || undefined} aria-checked={checked} onClick={() => !disabled && onSelect()}>
      {icon}
      <span>{label}</span>
      {checked !== undefined && <span className="menu__check" data-on={checked} aria-hidden="true" />}
      <span className="key__ring" aria-hidden="true" />
    </button>
  );
}

interface Props {
  status: { label: string; tone: StatusTone };
  mode: InteractionMode;
  onModeChange: (m: InteractionMode) => void;
  paused: boolean;
  onTogglePause: () => void;
  canAdjust: boolean;
  onAdjust: () => void;
  canCalibrate: boolean;
  onCalibrate: () => void;
  onSettings: () => void;
  onGlasses: () => void;
  cameraOpen: boolean;
  onToggleCamera: () => void;
  fullscreen: boolean;
  onFullscreen: () => void;
  devMode: boolean;
  diagnostics: boolean;
  onToggleDiagnostics: () => void;
  onLab: () => void;
  onGazeLab: () => void;
  engineLabel: string | null;
}

/** Minimal header: brand, readiness, and the few actions needed during typing. */
export function Header(p: Props) {
  const [menu, setMenu] = useState(false);
  const menuRef = useRef<HTMLDivElement>(null);
  const eye = p.mode === 'eye';

  useEffect(() => {
    if (!menu) return;
    const close = (e: PointerEvent) => {
      if (!menuRef.current?.contains(e.target as Node)) setMenu(false);
    };
    const esc = (e: KeyboardEvent) => e.key === 'Escape' && setMenu(false);
    window.addEventListener('pointerdown', close);
    window.addEventListener('keydown', esc);
    return () => {
      window.removeEventListener('pointerdown', close);
      window.removeEventListener('keydown', esc);
    };
  }, [menu]);

  const run = (fn: () => void) => () => {
    setMenu(false);
    fn();
  };

  return (
    <header className="header">
      <div className="brand">
        <span className="brand__mark" aria-hidden="true">
          <Eye size={18} strokeWidth={2} />
        </span>
        <span className="brand__name">EyeChat</span>
        {p.engineLabel && <span className="brand__tag">{p.engineLabel}</span>}
      </div>

      <div className="status" data-tone={p.status.tone} role="status" aria-live="polite">
        <span className="status__dot" aria-hidden="true" />
        {p.status.label}
      </div>

      <div className="header__actions">
        {eye && (
          <>
            <HeaderAction
              id="hdr-pause"
              label={p.paused ? 'Resume' : 'Pause'}
              icon={p.paused ? <Play size={18} aria-hidden /> : <Pause size={18} aria-hidden />}
              onSelect={p.onTogglePause}
              pauseSafe
              active={p.paused}
            />
            <HeaderAction id="hdr-adjust" label="Adjust" icon={<LocateFixed size={18} aria-hidden />} onSelect={p.onAdjust} disabled={!p.canAdjust} />
          </>
        )}
        <HeaderAction id="hdr-settings" label="Settings" icon={<Settings size={18} aria-hidden />} onSelect={p.onSettings} showLabel={false} />
        <div className="menu-anchor" ref={menuRef}>
          <HeaderAction id="hdr-more" label="More" icon={<Ellipsis size={18} aria-hidden />} onSelect={() => setMenu((m) => !m)} showLabel={false} active={menu} />
          {menu && (
            <div className="menu" role="menu">
              {eye && <MenuItem id="menu-calibrate" icon={<Crosshair size={17} aria-hidden />} label="Full calibration" onSelect={run(p.onCalibrate)} disabled={!p.canCalibrate} />}
              {eye && <MenuItem id="menu-camera" icon={<Camera size={17} aria-hidden />} label="Camera preview" onSelect={run(p.onToggleCamera)} checked={p.cameraOpen} />}
              <MenuItem id="menu-glasses" icon={<Glasses size={17} aria-hidden />} label="Glasses View" onSelect={run(p.onGlasses)} />
              <MenuItem
                id="menu-mode"
                icon={eye ? <MousePointer2 size={17} aria-hidden /> : <Eye size={17} aria-hidden />}
                label={eye ? 'Mouse simulation' : 'Real eye tracking'}
                onSelect={run(() => p.onModeChange(eye ? 'mouse' : 'eye'))}
              />
              <MenuItem
                id="menu-full"
                icon={p.fullscreen ? <Minimize size={17} aria-hidden /> : <Maximize size={17} aria-hidden />}
                label={p.fullscreen ? 'Exit fullscreen' : 'Fullscreen'}
                onSelect={run(p.onFullscreen)}
              />
              {p.devMode && (
                <>
                  <div className="menu__sep" role="separator" />
                  <MenuItem id="menu-diag" icon={<Activity size={17} aria-hidden />} label="Diagnostics" onSelect={run(p.onToggleDiagnostics)} checked={p.diagnostics} />
                  <MenuItem id="menu-gazelab" icon={<Crosshair size={17} aria-hidden />} label="Gaze Lab (letter test)" onSelect={run(p.onGazeLab)} />
                  <MenuItem id="menu-lab" icon={<FlaskConical size={17} aria-hidden />} label="Accuracy benchmark" onSelect={run(p.onLab)} />
                </>
              )}
            </div>
          )}
        </div>
      </div>
    </header>
  );
}
