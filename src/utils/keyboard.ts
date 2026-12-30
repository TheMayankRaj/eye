/**
 * Virtual keyboard layouts and a pure text-editing reducer.
 * The reducer has no side effects, so it is shared by the main composer and
 * the Glasses View, and is easy to unit test.
 */

export type ShiftState = 'off' | 'once' | 'lock';

export type KeyAction =
  | { type: 'char'; value: string }
  | { type: 'space' }
  | { type: 'backspace' }
  | { type: 'enter' }
  | { type: 'shift' }
  | { type: 'clear' }
  | { type: 'speak' }
  | { type: 'insert'; value: string };

export type KeyIcon = 'shift' | 'backspace' | 'enter' | 'space' | 'clear' | 'speak';

export interface KeyDef {
  id: string;
  label: string;
  action: KeyAction;
  /** Width in half-key units; every row is 20 half-units wide. */
  span: number;
  icon?: KeyIcon;
  ariaLabel?: string;
  variant?: 'char' | 'action';
}

export interface KeyRow {
  /** Leading gap in half-key units (for the staggered QWERTY rows). */
  offset?: number;
  keys: KeyDef[];
}

export const ROW_UNITS = 20;

const charKey = (c: string): KeyDef => ({
  id: `char-${c.codePointAt(0)}`,
  label: c,
  action: { type: 'char', value: c },
  span: 2,
  variant: 'char',
});

const SHIFT: KeyDef = {
  id: 'shift',
  label: 'Shift',
  action: { type: 'shift' },
  span: 3,
  icon: 'shift',
  variant: 'action',
};
const BACKSPACE: KeyDef = {
  id: 'backspace',
  label: 'Delete',
  ariaLabel: 'Backspace',
  action: { type: 'backspace' },
  span: 3,
  icon: 'backspace',
  variant: 'action',
};

const SPEAK: KeyDef = { id: 'speak', label: 'Speak', action: { type: 'speak' }, span: 3, icon: 'speak', variant: 'action' };
const ENTER: KeyDef = { id: 'enter', label: 'Enter', ariaLabel: 'New line', action: { type: 'enter' }, span: 3, icon: 'enter', variant: 'action' };
const space = (span: number): KeyDef => ({ id: 'space', label: 'Space', action: { type: 'space' }, span, icon: 'space', variant: 'action' });

const chars = (s: string) => [...s].map(charKey);

/**
 * V5 full keyboard: ONE permanent layout. Every key (digits, all 26 letters,
 * punctuation, Space, Backspace, Shift, Enter, Speak) is visible at the same
 * position at all times — no layers, no groups, no zoom, nothing hidden or
 * rearranged while typing.
 */
export const FULL_KEYBOARD: KeyRow[] = [
  { keys: chars('1234567890') },
  { keys: chars('qwertyuiop') },
  { offset: 1, keys: chars('asdfghjkl') },
  { keys: [SHIFT, ...chars('zxcvbnm'), BACKSPACE] },
  { keys: [...chars(',?'), space(8), charKey('.'), ENTER, SPEAK] },
];

/**
 * The V4 four-row letter layout (geometry only), kept so the benchmark can
 * compare the old and new keyboards under the same conditions. Its two layer
 * keys are replaced by punctuation keys of the same size; it is not shown in the app.
 */
export const V4_LETTER_LAYOUT: KeyRow[] = [
  { keys: chars('qwertyuiop') },
  { offset: 1, keys: chars('asdfghjkl') },
  { keys: [SHIFT, ...chars('zxcvbnm'), BACKSPACE] },
  { keys: [{ ...charKey(','), span: 3 }, charKey('?'), space(7), ENTER, { id: 'clear', label: 'Clear', action: { type: 'clear' }, span: 2, icon: 'clear', variant: 'action' }, SPEAK] },
];

export interface TextState {
  text: string;
  shift: ShiftState;
  /** Clear needs two selections within this window (performance.now() ms). */
  clearArmedUntil: number;
}

const SENTENCE_PUNCT = /^[.,?!]$/;

export const CLEAR_CONFIRM_MS = 3000;
export const MAX_MESSAGE_LENGTH = 1000;

/** Capitalise at the start of the message and after sentence-ending punctuation. */
export function shouldAutoCapitalize(text: string): boolean {
  return text.trim().length === 0 || /[.!?\n]\s*$/.test(text);
}

export function createTextState(text = ''): TextState {
  return { text, shift: shouldAutoCapitalize(text) ? 'once' : 'off', clearArmedUntil: 0 };
}

function afterEdit(state: TextState, text: string): TextState {
  const shift: ShiftState = state.shift === 'lock' ? 'lock' : shouldAutoCapitalize(text) ? 'once' : 'off';
  return { ...state, text: text.slice(0, MAX_MESSAGE_LENGTH), shift, clearArmedUntil: 0 };
}

/** Replace the whole text (e.g. after applying a word suggestion), keeping shift/auto-capitalisation consistent. */
export function withText(state: TextState, text: string): TextState {
  return afterEdit(state, text);
}

export function isLetter(c: string): boolean {
  return c.toLowerCase() !== c.toUpperCase();
}

export function applyKey(state: TextState, action: KeyAction, now: number): TextState {
  switch (action.type) {
    case 'char': {
      const c = action.value;
      if (SENTENCE_PUNCT.test(c)) {
        // Attach punctuation to the previous word ("hello ," → "hello,") and add the
        // space after it when it follows a letter (never inside numbers like 3.5).
        const base = state.text.replace(/ $/, '');
        const auto = isLetter(base.slice(-1)) ? ' ' : '';
        return afterEdit(state, base + c + auto);
      }
      const upper = state.shift !== 'off' && isLetter(c);
      return afterEdit(state, state.text + (upper ? c.toUpperCase() : c));
    }
    case 'space':
      // The space after punctuation is already there (added automatically): don't double it.
      if (/[.,?!] $/.test(state.text)) return state;
      return afterEdit(state, state.text + ' ');
    case 'enter':
      return afterEdit(state, state.text + '\n');
    case 'backspace':
      return afterEdit(state, [...state.text].slice(0, -1).join(''));
    case 'insert': {
      const needsSpace = state.text.length > 0 && !/\s$/.test(state.text);
      return afterEdit(state, state.text + (needsSpace ? ' ' : '') + action.value);
    }
    case 'shift': {
      const next: Record<ShiftState, ShiftState> = { off: 'once', once: 'lock', lock: 'off' };
      return { ...state, shift: next[state.shift], clearArmedUntil: 0 };
    }
    case 'clear':
      if (state.text.length === 0) return state;
      if (state.clearArmedUntil > 0 && now <= state.clearArmedUntil) {
        return afterEdit(state, '');
      }
      return { ...state, clearArmedUntil: now + CLEAR_CONFIRM_MS };
    case 'speak':
      return state;
  }
}

export function displayLabel(key: KeyDef, shift: ShiftState): string {
  if (key.action.type === 'char' && isLetter(key.label)) {
    return shift === 'off' ? key.label.toLowerCase() : key.label.toUpperCase();
  }
  return key.label;
}

export const QUICK_PHRASES = [
  'Hello',
  'Yes',
  'No',
  'Thank you',
  'I need help',
  'I need water',
  'Please wait',
  'I am fine',
];
