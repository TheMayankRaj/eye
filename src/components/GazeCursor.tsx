import type { CSSProperties, Ref } from 'react';
import type { PointerColor } from '../utils/settings';

interface Props {
  ref: Ref<HTMLDivElement>;
  size: number;
  color: PointerColor;
  simulation: boolean;
  /** Show the measured (unfiltered) gaze as a small dot (diagnostics). */
  showRaw?: boolean;
}

/**
 * Subtle circular interaction cursor. Position, visibility, motion state and the
 * dwell ring are updated directly by the selection loop (useDwellSelection).
 * With Snap to Item it rests on the candidate item; the measured gaze is unchanged.
 */
export function GazeCursor({ ref, size, color, simulation, showRaw }: Props) {
  return (
    <div
      ref={ref}
      className="gaze-cursor"
      data-visible="false"
      data-state="idle"
      data-motion="fixation"
      data-color={color}
      data-sim={simulation}
      style={{ '--cursor-size': `${size}px` } as CSSProperties}
      aria-hidden="true"
    >
      <div className="gaze-cursor__ring" />
      <div className="gaze-cursor__dot" />
      {showRaw && <div className="gaze-cursor__raw" />}
      {simulation && <span className="gaze-cursor__tag">SIM</span>}
    </div>
  );
}
