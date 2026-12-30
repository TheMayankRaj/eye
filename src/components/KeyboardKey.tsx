import { ArrowBigUp, ArrowBigUpDash, CornerDownLeft, Delete, Eraser, Space, Volume2, VolumeX } from 'lucide-react';
import { useGazeTarget } from '../hooks/useGazeTargets';
import type { KeyDef, KeyIcon } from '../utils/keyboard';

interface Props {
  gazeId: string;
  def: KeyDef;
  label: string;
  onPress: () => void;
  active?: boolean;
  warning?: boolean;
  iconOverride?: KeyIcon | 'shift-lock' | 'stop';
}

function KeyIconView({ icon }: { icon: Props['iconOverride'] }) {
  const p = { size: '1.1em', strokeWidth: 1.75, 'aria-hidden': true };
  switch (icon) {
    case 'shift':
      return <ArrowBigUp {...p} />;
    case 'shift-lock':
      return <ArrowBigUpDash {...p} />;
    case 'backspace':
      return <Delete {...p} />;
    case 'enter':
      return <CornerDownLeft {...p} />;
    case 'space':
      return <Space {...p} />;
    case 'clear':
      return <Eraser {...p} />;
    case 'speak':
      return <Volume2 {...p} />;
    case 'stop':
      return <VolumeX {...p} />;
    default:
      return null;
  }
}

/** One gaze-selectable key. Mouse click / keyboard activation also work. */
export function KeyboardKey({ gazeId, def, label, onPress, active, warning, iconOverride }: Props) {
  // Destructive Clear needs a longer, more intentional dwell.
  const ref = useGazeTarget<HTMLButtonElement>(gazeId, onPress, def.action.type === 'clear' ? 1.6 : 1, { zoomable: def.action.type === 'char' });
  const icon = iconOverride ?? def.icon;
  return (
    <button
      ref={ref}
      type="button"
      className={`key key--${def.variant ?? 'char'}`}
      data-active={active || undefined}
      data-warning={warning || undefined}
      style={{ gridColumn: `span ${def.span}` }}
      aria-label={def.ariaLabel && label === def.label ? def.ariaLabel : label}
      aria-pressed={def.action.type === 'shift' ? !!active : undefined}
      onClick={onPress}
    >
      <span className="key__label">
        {icon && <KeyIconView icon={icon} />}
        {(!icon || def.variant === 'action') && <span>{label}</span>}
      </span>
      <span className="key__ring" aria-hidden="true" />
    </button>
  );
}
