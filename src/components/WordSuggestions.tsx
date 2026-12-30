import { useGazeTarget } from '../hooks/useGazeTargets';
import type { Suggestion } from '../keyboard/wordPrediction';

export const SUGGESTION_SLOTS = 3;

function Slot({ id, suggestion, onSelect }: { id: string; suggestion: Suggestion | null; onSelect: (w: string) => void }) {
  const ref = useGazeTarget<HTMLButtonElement>(id, () => suggestion && onSelect(suggestion.word));
  return (
    <button
      ref={ref}
      type="button"
      className="suggestion"
      data-kind={suggestion?.kind}
      aria-disabled={!suggestion || undefined}
      onClick={() => suggestion && onSelect(suggestion.word)}
    >
      <span className="suggestion__word">{suggestion?.word ?? ''}</span>
      {suggestion?.kind === 'spelling' && <small>spelling</small>}
      <span className="key__ring" aria-hidden="true" />
    </button>
  );
}

/**
 * Three large, fixed-position suggestion cards above the keyboard. The parent
 * freezes the list while the gaze rests on a card, so targets never change under it.
 */
export function WordSuggestions({ suggestions, onSelect, idPrefix = '' }: { suggestions: Suggestion[]; onSelect: (w: string) => void; idPrefix?: string }) {
  return (
    <div className="suggestions" role="group" aria-label="Word suggestions">
      {Array.from({ length: SUGGESTION_SLOTS }, (_, i) => (
        <Slot key={i} id={`${idPrefix}sugg-${i}`} suggestion={suggestions[i] ?? null} onSelect={onSelect} />
      ))}
    </div>
  );
}
