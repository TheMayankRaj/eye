import { Bell, LogOut, Send } from 'lucide-react';
import { useCallback, useEffect, useState, type ReactNode } from 'react';
import { useGazeTarget } from '../hooks/useGazeTargets';
import type { SpeechApi } from '../hooks/useSpeech';
import { applyKey, createTextState, type KeyAction, type TextState } from '../utils/keyboard';
import { VirtualKeyboard } from './VirtualKeyboard';

interface ThreadMessage {
  from: 'them' | 'me';
  text: string;
  time: string;
}

const INCOMING = { sender: 'Alex', text: 'Are you available for the meeting?' };
const QUICK_REPLIES = ['Yes', 'No', 'In 5 minutes', 'Can we reschedule?'];

const clock = () => new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

function HudButton({ id, onSelect, children, className = '' }: { id: string; onSelect: () => void; children: ReactNode; className?: string }) {
  const ref = useGazeTarget<HTMLButtonElement>(id, onSelect);
  return (
    <button ref={ref} type="button" className={`glass-btn ${className}`} onClick={onSelect}>
      {children}
      <span className="key__ring" aria-hidden="true" />
    </button>
  );
}

interface Props {
  onExit: () => void;
  speech: SpeechApi;
  /** Short status line, e.g. "Tracking" / "Simulation mode". */
  trackingLabel: string;
  trackingOk: boolean;
  simulation: boolean;
}

/**
 * Glasses View — a first-person HUD simulation of how EyeChat could look
 * inside future smart glasses. Replies stay inside this local demo.
 */
export function GlassesView({ onExit, speech, trackingLabel, trackingOk, simulation }: Props) {
  const [text, setText] = useState<TextState>(() => createTextState());
  const [now, setNow] = useState(() => performance.now());
  const [time, setTime] = useState(clock);
  const [notification, setNotification] = useState(false);
  const [thread, setThread] = useState<ThreadMessage[]>([]);
  const [sentFlash, setSentFlash] = useState(false);

  useEffect(() => {
    const t = window.setTimeout(() => setNotification(true), 1500);
    const c = window.setInterval(() => setTime(clock()), 15000);
    return () => {
      window.clearTimeout(t);
      window.clearInterval(c);
    };
  }, []);

  useEffect(() => {
    if (!text.clearArmedUntil) return;
    const t = window.setTimeout(() => setNow(performance.now()), Math.max(text.clearArmedUntil - performance.now(), 0) + 20);
    return () => window.clearTimeout(t);
  }, [text.clearArmedUntil]);

  const onAction = useCallback(
    (action: KeyAction) => {
      if (action.type === 'speak') {
        speech.toggle(text.text);
        return;
      }
      const t = performance.now();
      setNow(t);
      setText((s) => applyKey(s, action, t));
    },
    [speech, text.text],
  );

  const openThread = () => {
    setNotification(false);
    setThread((th) => (th.length ? th : [{ from: 'them', text: INCOMING.text, time: clock() }]));
  };

  const send = () => {
    const msg = text.text.trim();
    if (!msg) return;
    setThread((th) => [...(th.length ? th : [{ from: 'them' as const, text: INCOMING.text, time: clock() }]), { from: 'me', text: msg, time: clock() }]);
    setText(createTextState());
    setNotification(false);
    setSentFlash(true);
    window.setTimeout(() => setSentFlash(false), 2200);
  };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onExit();
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onExit]);

  return (
    <div className="glasses" role="region" aria-label="Glasses View — smart glasses simulation">
      <div className="glasses__lens" aria-hidden="true" />

      <div className="glasses__status">
        <span className="glasses__badge">Smart glasses simulation</span>
        <span className="glasses__status-right">
          <span className="chip__dot" data-ok={trackingOk} aria-hidden="true" />
          {simulation ? 'Simulation mode · mouse' : trackingLabel}
          <span className="glasses__time">{time}</span>
        </span>
      </div>

      <div className="glasses__center">
        {notification && (
          <div className="glass-notify" role="status">
            <Bell size={16} aria-hidden />
            <div>
              <strong>{INCOMING.sender}</strong>
              <span>{INCOMING.text}</span>
            </div>
            <HudButton id="g-open" onSelect={openThread} className="glass-btn--small">
              Reply
            </HudButton>
          </div>
        )}

        {thread.length > 0 && (
          <ul className="glass-thread" aria-label="Conversation (local demo)">
            {thread.map((m, i) => (
              <li key={i} data-from={m.from}>
                <span className="glass-thread__who">{m.from === 'them' ? INCOMING.sender : 'You'} · {m.time}</span>
                <span>{m.text}</span>
              </li>
            ))}
          </ul>
        )}

        {thread.length > 0 && (
          <div className="glass-replies">
            {QUICK_REPLIES.map((r) => (
              <HudButton key={r} id={`g-reply-${r}`} onSelect={() => onAction({ type: 'insert', value: r })} className="glass-btn--small">
                {r}
              </HudButton>
            ))}
          </div>
        )}

        <div className="glass-composer">
          <span className="glass-composer__text">
            {text.text || <span className="composer__placeholder">Compose reply…</span>}
            <span className="caret" aria-hidden="true" />
          </span>
          <HudButton id="g-send" onSelect={send} className="glass-btn--send">
            <Send size={16} aria-hidden /> Reply
          </HudButton>
        </div>
        {sentFlash && <div className="glass-sent">Reply saved in this local demo — no real message was sent.</div>}
      </div>

      <div className="glasses__keyboard">
        <VirtualKeyboard state={text} onAction={onAction} speaking={speech.speaking} now={now} idPrefix="g-kb-" compact />
      </div>

      <div className="glasses__footer">
        {!notification && thread.length === 0 && (
          <HudButton id="g-sim" onSelect={() => setNotification(true)} className="glass-btn--small">
            <Bell size={14} aria-hidden /> Simulate incoming message
          </HudButton>
        )}
        <HudButton id="g-exit" onSelect={onExit} className="glass-btn--small">
          <LogOut size={14} aria-hidden /> Exit Glasses View
        </HudButton>
      </div>
    </div>
  );
}
