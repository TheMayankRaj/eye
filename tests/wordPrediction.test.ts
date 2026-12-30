import { describe, expect, it } from 'vitest';
import { applySuggestion, currentWordInfo, editDistance, WordPredictor } from '../src/keyboard/wordPrediction';

const words = (p: WordPredictor, text: string, n = 4) => p.suggest(text, n).map((s) => s.word.toLowerCase());
const plain = () => new WordPredictor({ hinglish: false, personalization: true });

describe('WordPredictor', () => {
  it('completes common words from one letter (H → hi / hello / help …)', () => {
    const w = words(plain(), 'h');
    expect(w.length).toBe(4);
    expect(w.some((x) => ['hi', 'hello', 'help', 'he', 'how', 'have'].includes(x))).toBe(true);
    expect(w.every((x) => x.startsWith('h'))).toBe(true);
  });

  it('completes THA → thank / thanks / that', () => {
    const w = words(plain(), 'tha');
    expect(w).toEqual(expect.arrayContaining(['thank']));
    expect(w.some((x) => x === 'that' || x === 'thanks')).toBe(true);
  });

  it('completes PLE → please and offers spelling corrections (watre → water)', () => {
    const all = words(plain(), 'ple');
    expect(all).toContain('please');
    const sp = plain().suggest('watre', 4);
    expect(sp.some((x) => x.word === 'water' && x.kind === 'spelling')).toBe(true);
  });

  it('predicts the next word after a space', () => {
    const s = plain().suggest('I need ', 4);
    expect(s.every((x) => x.kind === 'next')).toBe(true);
    expect(s.map((x) => x.word)).toEqual(expect.arrayContaining(['help']));
  });

  it('still fills the slots after a word with no known bigram', () => {
    const s = plain().suggest('Hello ', 4);
    expect(s).toHaveLength(4);
    expect(s.every((x) => x.kind === 'next')).toBe(true);
  });

  it('offers sentence starters for empty text', () => {
    expect(plain().suggest('', 4).length).toBeGreaterThan(0);
    expect(plain().suggest('', 4)[0].word[0]).toMatch(/[A-Z]/);
  });

  it('never changes the text by itself (no auto-replace)', () => {
    const text = 'helo';
    const p = plain();
    p.suggest(text, 4);
    expect(text).toBe('helo');
    expect(applySuggestion(text, 'hello')).toBe('hello ');
  });

  it('matches capitalisation of the typed prefix', () => {
    expect(plain().suggest('Tha', 3)[0].word[0]).toBe('T');
    expect(plain().suggest('i', 4).map((s) => s.word)).toContain('I');
  });

  it('learns user words and bigrams, and can be turned off', () => {
    const p = plain();
    for (let i = 0; i < 3; i++) p.observe('my dog is call', 'my dog is calle'), p.observe('Ravi', 'Ravi ');
    expect(p.user.unigrams.ravi).toBe(3);
    expect(words(p, 'rav')).toContain('ravi');
    const off = new WordPredictor({ hinglish: false, personalization: false }, { unigrams: { ravi: 9 }, bigrams: {} });
    off.observe('Ravi', 'Ravi ');
    expect(off.user.unigrams.ravi).toBe(9);
    expect(words(off, 'rav')).not.toContain('ravi');
  });

  it('adds Hinglish words only when enabled', () => {
    const en = words(plain(), 'ach', 5);
    const hi = words(new WordPredictor({ hinglish: true, personalization: false }), 'ach', 5);
    expect(hi).toContain('acha');
    expect(en).not.toContain('acha');
  });

  it('returns at most the requested number of slots, without duplicates', () => {
    const w = words(plain(), 'th', 5);
    expect(w.length).toBeLessThanOrEqual(5);
    expect(new Set(w).size).toBe(w.length);
  });
});

describe('text helpers', () => {
  it('splits the current word and previous word', () => {
    expect(currentWordInfo('I want wat')).toMatchObject({ prefix: 'wat', prevWord: 'want', sentenceStart: false });
    expect(currentWordInfo('Done. ')).toMatchObject({ prefix: '', sentenceStart: true, prevWord: null });
  });

  it('edit distance handles transpositions', () => {
    expect(editDistance('teh', 'the')).toBe(1);
    expect(editDistance('abc', 'abc')).toBe(0);
    expect(editDistance('a', 'abcdef', 2)).toBe(3);
  });

  it('applySuggestion replaces only the current word', () => {
    expect(applySuggestion('I need wa', 'water')).toBe('I need water ');
    expect(applySuggestion('I need ', 'help')).toBe('I need help ');
  });
});
