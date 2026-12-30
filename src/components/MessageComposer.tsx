import { Check, Copy, Eraser, Volume2, VolumeX } from 'lucide-react';
import { useLayoutEffect, useRef, useState, type ReactNode } from 'react';
import { useGazeTarget } from '../hooks/useGazeTargets';
import { MAX_MESSAGE_LENGTH } from '../utils/keyboard';

interface Props {
  text: string;
  clearArmed: boolean;
  speaking: boolean;
  ttsSupported: boolean;
  onClear: () => void;
  onSpeak: () => void;
  /** Notices shown over the message text (never over the actions or the keyboard). */
  overlay?: ReactNode;
}

function ActionButton({
  id,
  label,
  onSelect,
  children,
  warning,
  disabled,
  dwellScale,
}: {
  id: string;
  label: string;
  onSelect: () => void;
  children: ReactNode;
  warning?: boolean;
  disabled?: boolean;
  dwellScale?: number;
}) {
  const ref = useGazeTarget<HTMLButtonElement>(id, () => !disabled && onSelect(), dwellScale);
  return (
    <button
      ref={ref}
      type="button"
      className="button button--gaze composer__action"
      data-warning={warning || undefined}
      aria-disabled={disabled || undefined}
      onClick={() => !disabled && onSelect()}
    >
      {children}
      <span>{label}</span>
      <span className="key__ring" aria-hidden="true" />
    </button>
  );
}

/** Large message panel showing the composed text with a blinking caret. */
export function MessageComposer({ text, clearArmed, speaking, ttsSupported, onClear, onSpeak, overlay }: Props) {
  const [copied, setCopied] = useState(false);
  const textRef = useRef<HTMLDivElement>(null);
  // Keep the line being typed in view: a gaze-only user cannot scroll the message.
  useLayoutEffect(() => {
    const el = textRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [text]);

  const copy = async () => {
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      setCopied(false);
    }
  };

  return (
    <section className="panel composer" aria-label="Message">
      <div className="panel__label">
        <span>Message</span>
        <span className="composer__count" aria-live="off">
          {text.length} / {MAX_MESSAGE_LENGTH}
        </span>
      </div>
      <div ref={textRef} className="composer__text" aria-live="polite" aria-atomic="false">
        {text ? <span>{text}</span> : <span className="composer__placeholder">Look at a key to start typing…</span>}
        <span className="caret" aria-hidden="true" />
      </div>
      {overlay}
      <div className="composer__actions">
        <ActionButton id="msg-speak" label={speaking ? 'Stop' : 'Speak'} onSelect={onSpeak} disabled={!ttsSupported}>
          {speaking ? <VolumeX size={18} aria-hidden /> : <Volume2 size={18} aria-hidden />}
        </ActionButton>
        <ActionButton id="msg-copy" label={copied ? 'Copied' : 'Copy'} onSelect={copy} disabled={!text}>
          {copied ? <Check size={18} aria-hidden /> : <Copy size={18} aria-hidden />}
        </ActionButton>
        <ActionButton
          id="msg-clear"
          label={clearArmed ? 'Confirm clear' : 'Clear'}
          onSelect={onClear}
          warning={clearArmed}
          disabled={!text}
          dwellScale={1.6}
        >
          <Eraser size={18} aria-hidden />
        </ActionButton>
      </div>
    </section>
  );
}
