import { ChevronDown, ChevronUp, MessageSquare } from 'lucide-react';
import { useGazeTarget } from '../hooks/useGazeTargets';
import { QUICK_PHRASES } from '../utils/keyboard';

function Phrase({ text, onSelect }: { text: string; onSelect: (t: string) => void }) {
  const ref = useGazeTarget<HTMLButtonElement>(`phrase-${text}`, () => onSelect(text));
  return (
    <button ref={ref} type="button" className="phrase" onClick={() => onSelect(text)}>
      <span>{text}</span>
      <span className="key__ring" aria-hidden="true" />
    </button>
  );
}

interface Props {
  open: boolean;
  onToggle: () => void;
  onSelect: (phrase: string) => void;
}

/** Collapsible panel of common phrases, selectable by gaze dwell. */
export function QuickPhrases({ open, onToggle, onSelect }: Props) {
  const toggleRef = useGazeTarget<HTMLButtonElement>('phrases-toggle', onToggle);
  return (
    <section className="phrases" aria-label="Quick phrases">
      <button
        ref={toggleRef}
        type="button"
        className="phrases__toggle"
        aria-expanded={open}
        onClick={onToggle}
      >
        <MessageSquare size={16} aria-hidden />
        <span>Quick phrases</span>
        {open ? <ChevronUp size={16} aria-hidden /> : <ChevronDown size={16} aria-hidden />}
        <span className="key__ring" aria-hidden="true" />
      </button>
      {open && (
        <div className="phrases__list">
          {QUICK_PHRASES.map((p) => (
            <Phrase key={p} text={p} onSelect={onSelect} />
          ))}
        </div>
      )}
    </section>
  );
}
