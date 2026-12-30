import { displayLabel, FULL_KEYBOARD, type KeyAction, type KeyDef, type TextState } from '../utils/keyboard';
import { KeyboardKey } from './KeyboardKey';

interface Props {
  state: TextState;
  onAction: (action: KeyAction) => void;
  speaking: boolean;
  now: number;
  idPrefix?: string;
  compact?: boolean;
}

/** The permanent full keyboard (digits, letters, punctuation, actions) on a 20-column (half-key) grid. Key positions never change. */
export function VirtualKeyboard({ state, onAction, speaking, now, idPrefix = 'kb-', compact }: Props) {
  const rows = FULL_KEYBOARD;
  const clearArmed = state.clearArmedUntil > 0 && now <= state.clearArmedUntil;

  const keyProps = (def: KeyDef) => {
    const base = { label: displayLabel(def, state.shift) } as {
      label: string;
      active?: boolean;
      warning?: boolean;
      iconOverride?: 'shift-lock' | 'stop';
    };
    if (def.action.type === 'shift') {
      base.active = state.shift !== 'off';
      if (state.shift === 'lock') {
        base.iconOverride = 'shift-lock';
        base.label = 'Caps';
      }
    }
    if (def.action.type === 'clear' && clearArmed) {
      base.warning = true;
      base.label = 'Confirm';
    }
    if (def.action.type === 'speak' && speaking) {
      base.iconOverride = 'stop';
      base.label = 'Stop';
    }
    return base;
  };

  return (
    <div className={`keyboard${compact ? ' keyboard--compact' : ''}`} role="group" aria-label="Virtual keyboard">
      {rows.map((row, i) => (
        <div className="keyboard__row" key={i}>
          {row.offset ? <span style={{ gridColumn: `span ${row.offset}` }} aria-hidden="true" /> : null}
          {row.keys.map((def) => (
            <KeyboardKey
              key={def.id}
              gazeId={`${idPrefix}${def.id}`}
              def={def}
              onPress={() => onAction(def.action)}
              {...keyProps(def)}
            />
          ))}
        </div>
      ))}
    </div>
  );
}
