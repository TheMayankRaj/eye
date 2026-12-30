import { describe, expect, it } from 'vitest';
import { applyKey, createTextState, displayLabel, FULL_KEYBOARD, ROW_UNITS, V4_LETTER_LAYOUT, type KeyAction, type TextState } from '../src/utils/keyboard';

const run = (actions: KeyAction[], start: TextState = createTextState(), now = 0) =>
  actions.reduce((s, a) => applyKey(s, a, now), start);
const ch = (value: string): KeyAction => ({ type: 'char', value });

describe('keyboard layouts', () => {
  it('every row fills exactly 20 half-key units', () => {
    for (const rows of [FULL_KEYBOARD, V4_LETTER_LAYOUT]) {
      for (const row of rows) {
        const units = (row.offset ?? 0) * 2 + row.keys.reduce((s, k) => s + k.span, 0);
        expect([ROW_UNITS, ROW_UNITS + (row.offset ?? 0)]).toContain(units);
      }
    }
  });

  it('V5: one permanent layout with digits, all 26 letters, punctuation and every action key', () => {
    const labels = FULL_KEYBOARD.flatMap((r) => r.keys.map((k) => k.label.toUpperCase())).join('');
    expect(labels).toContain('1234567890');
    expect(labels).toContain('QWERTYUIOP');
    expect(labels).toContain('ASDFGHJKL');
    expect(labels).toContain('ZXCVBNM');
    const letters = FULL_KEYBOARD.flatMap((r) => r.keys.filter((k) => /^[a-z]$/.test(k.label)).map((k) => k.label));
    expect(new Set(letters).size).toBe(26);
    for (const c of [',', '.', '?']) expect(FULL_KEYBOARD.some((r) => r.keys.some((k) => k.label === c))).toBe(true);
    const actions = FULL_KEYBOARD.flatMap((r) => r.keys.map((k) => k.action.type));
    for (const a of ['space', 'backspace', 'shift', 'enter', 'speak']) expect(actions).toContain(a);
    // No layer switching exists any more: nothing can hide or rearrange keys.
    expect(actions.every((a) => ['char', 'space', 'backspace', 'shift', 'enter', 'speak'].includes(a))).toBe(true);
    // Unique ids → stable gaze targets.
    const ids = FULL_KEYBOARD.flatMap((r) => r.keys.map((k) => k.id));
    expect(new Set(ids).size).toBe(ids.length);
  });
});

describe('applyKey', () => {
  it('auto-capitalises the first letter and then types lowercase', () => {
    expect(run([ch('h'), ch('i')]).text).toBe('Hi');
  });

  it('handles space, backspace and enter', () => {
    const s = run([ch('h'), ch('i'), { type: 'space' }, ch('x'), { type: 'backspace' }, { type: 'enter' }]);
    expect(s.text).toBe('Hi \n');
  });

  it('backspace on empty text is safe', () => {
    expect(run([{ type: 'backspace' }]).text).toBe('');
  });

  it('shift cycles off → once → lock → off and one-shot shift releases after a letter', () => {
    let s = run([ch('a'), ch('b')]); // "Ab", shift off
    expect(s.shift).toBe('off');
    s = run([{ type: 'shift' }, ch('c'), ch('d')], s);
    expect(s.text).toBe('AbCd');
    s = run([{ type: 'shift' }, { type: 'shift' }, ch('e'), ch('f')], s);
    expect(s.shift).toBe('lock');
    expect(s.text).toBe('AbCdEF');
    s = run([{ type: 'shift' }], s);
    expect(s.shift).toBe('off');
  });

  it('capitalises after sentence-ending punctuation', () => {
    const s = run([ch('o'), ch('k'), ch('.'), { type: 'space' }, ch('n')]);
    expect(s.text).toBe('Ok. N');
  });

  it('clear requires confirmation within the time window', () => {
    let s = run([ch('a'), ch('b')]);
    s = applyKey(s, { type: 'clear' }, 1000);
    expect(s.text).toBe('Ab');
    expect(s.clearArmedUntil).toBeGreaterThan(1000);
    s = applyKey(s, { type: 'clear' }, 2000);
    expect(s.text).toBe('');
  });

  it('clear confirmation expires', () => {
    let s = run([ch('a')]);
    s = applyKey(s, { type: 'clear' }, 0);
    s = applyKey(s, { type: 'clear' }, 10_000);
    expect(s.text).toBe('A');
  });

  it('inserts phrases with spacing', () => {
    const s = run([{ type: 'insert', value: 'Hello' }, { type: 'insert', value: 'I need water' }]);
    expect(s.text).toBe('Hello I need water');
  });

  it('attaches punctuation to the word and spaces after it, but not inside numbers', () => {
    expect(run([ch('h'), ch('i'), { type: 'space' }, ch(',')]).text).toBe('Hi, ');
    expect(run([ch('h'), ch('i'), ch('?')]).text).toBe('Hi? ');
    expect(run([ch('3'), ch('.'), ch('5')]).text).toBe('3.5');
    // After a sentence end the next letter is capitalised.
    expect(run([ch('h'), ch('i'), ch('.'), ch('o'), ch('k')]).text).toBe('Hi. Ok');
  });

  it('shows key labels in the current case', () => {
    const q = FULL_KEYBOARD[1].keys[0];
    expect(displayLabel(q, 'off')).toBe('q');
    expect(displayLabel(q, 'once')).toBe('Q');
  });
});
