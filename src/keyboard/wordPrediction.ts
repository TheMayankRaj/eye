/**
 * Offline word prediction and completion.
 *
 * - Completions: dictionary words starting with the current prefix, ranked by
 *   a Zipf-like frequency weight, communication-word boost, bigram context
 *   (previous word) and the user's own usage (if personalisation is on).
 * - Next-word prediction after a space, from seed + learned bigrams.
 * - Phrase cards ("thank" → "thank you") so a whole phrase costs one selection.
 * - The typed word itself first when it is already a real word ("he" → HE, HELLO, HELP).
 * - Spelling suggestions (edit distance ≤ 1–2) when nothing completes.
 * Suggestions are only ever applied by explicit selection — never auto-replaced.
 */
import { COMMUNICATION_WORDS, ENGLISH_WORDS, FALLBACK_NEXT, HINGLISH_BIGRAMS, HINGLISH_WORDS, PHRASE_COMPLETIONS, SEED_BIGRAMS, START_WORDS } from './lexicon';

export type SuggestionKind = 'completion' | 'next' | 'spelling' | 'phrase';

export interface Suggestion {
  word: string;
  kind: SuggestionKind;
}

export interface UserLexicon {
  unigrams: Record<string, number>;
  bigrams: Record<string, number>;
}

export interface PredictorOptions {
  hinglish: boolean;
  personalization: boolean;
}

const tokenize = (s: string) =>
  s
    .toLowerCase()
    .split(/\s+/)
    .map((w) => w.trim())
    .filter(Boolean);

function buildRanks(words: string[]): Map<string, number> {
  const ranks = new Map<string, number>();
  for (const w of words) if (!ranks.has(w)) ranks.set(w, ranks.size);
  return ranks;
}

const ENGLISH_RANKS = buildRanks(tokenize(ENGLISH_WORDS));
const HINGLISH_RANKS = buildRanks(tokenize(HINGLISH_WORDS));

/** Split text into the word being typed and the word before it. */
export function currentWordInfo(text: string): { prefix: string; start: number; prevWord: string | null; sentenceStart: boolean } {
  const m = /[A-Za-z']*$/.exec(text);
  const prefix = m ? m[0] : '';
  const start = text.length - prefix.length;
  const before = text.slice(0, start);
  const prevMatch = /([A-Za-z']+)[^A-Za-z']*$/.exec(before);
  const sentenceStart = before.trim().length === 0 || /[.!?\n]\s*$/.test(before);
  return { prefix, start, prevWord: prevMatch && !sentenceStart ? prevMatch[1].toLowerCase() : null, sentenceStart };
}

function matchCase(word: string, prefix: string, sentenceStart: boolean): string {
  if (word === 'i' || word.startsWith("i'")) return 'I' + word.slice(1);
  if (prefix.length > 1 && prefix === prefix.toUpperCase() && /[A-Z]/.test(prefix)) return word.toUpperCase();
  if ((prefix && prefix[0] === prefix[0].toUpperCase() && /[A-Z]/.test(prefix[0])) || (!prefix && sentenceStart)) {
    return word[0].toUpperCase() + word.slice(1);
  }
  return word;
}

/** Damerau-Levenshtein (optimal string alignment) distance with an early-exit bound. */
export function editDistance(a: string, b: string, max = 3): number {
  if (Math.abs(a.length - b.length) > max) return max + 1;
  const d: number[][] = Array.from({ length: a.length + 1 }, (_, i) => [i, ...new Array<number>(b.length).fill(0)]);
  for (let j = 1; j <= b.length; j++) d[0][j] = j;
  for (let i = 1; i <= a.length; i++) {
    let rowMin = Infinity;
    for (let j = 1; j <= b.length; j++) {
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      d[i][j] = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost);
      if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) d[i][j] = Math.min(d[i][j], d[i - 2][j - 2] + 1);
      rowMin = Math.min(rowMin, d[i][j]);
    }
    if (rowMin > max) return max + 1;
  }
  return d[a.length][b.length];
}

export class WordPredictor {
  user: UserLexicon;
  constructor(
    public options: PredictorOptions,
    user?: UserLexicon,
  ) {
    this.user = user ?? { unigrams: {}, bigrams: {} };
  }

  private baseWeight(word: string): number {
    const r = ENGLISH_RANKS.get(word);
    const h = this.options.hinglish ? HINGLISH_RANKS.get(word) : undefined;
    let w = 0;
    if (r !== undefined) w = Math.max(w, 1 / (r + 25));
    if (h !== undefined) w = Math.max(w, 0.8 / (h + 25));
    if (COMMUNICATION_WORDS.has(word)) w *= 2.5;
    return w;
  }

  private bigramNext(prev: string | null): string[] {
    if (!prev) return [];
    const seeds = [...(SEED_BIGRAMS[prev] ?? []), ...(this.options.hinglish ? (HINGLISH_BIGRAMS[prev] ?? []) : [])];
    const learned = this.options.personalization
      ? Object.entries(this.user.bigrams)
          .filter(([k]) => k.startsWith(prev + ' '))
          .sort((a, b) => b[1] - a[1])
          .map(([k]) => k.slice(prev.length + 1))
      : [];
    return [...new Set([...learned, ...seeds])];
  }

  private vocabulary(): string[] {
    const words = new Set<string>(ENGLISH_RANKS.keys());
    if (this.options.hinglish) HINGLISH_RANKS.forEach((_, w) => words.add(w));
    if (this.options.personalization) {
      for (const [w, n] of Object.entries(this.user.unigrams)) if (n >= 2) words.add(w);
    }
    return [...words];
  }

  private score(word: string, prev: string | null, nextList: string[]): number {
    let s = this.baseWeight(word);
    if (this.options.personalization) {
      const u = this.user.unigrams[word] ?? 0;
      s = s * (1 + 2 * Math.log1p(u)) + (u >= 2 ? 0.004 * u : 0);
    }
    const idx = nextList.indexOf(word);
    if (prev && idx >= 0) s += 0.08 / (idx + 1) + 0.02;
    return s;
  }

  suggest(text: string, count = 3): Suggestion[] {
    const { prefix, prevWord, sentenceStart } = currentWordInfo(text);
    const lower = prefix.toLowerCase();
    const nextList = this.bigramNext(prevWord);
    const out: Suggestion[] = [];
    const seen = new Set<string>();
    const push = (w: string, kind: SuggestionKind) => {
      if (seen.has(w) || out.length >= count) return;
      seen.add(w);
      out.push({ word: matchCase(w, prefix, sentenceStart), kind });
    };

    if (!lower) {
      if (/[A-Za-z']$/.test(text)) return [];
      if (prevWord) nextList.slice(0, count).forEach((w) => push(w, 'next'));
      // Keep the slots useful when no (or few) bigrams are known for the previous word.
      (sentenceStart || !prevWord ? START_WORDS : FALLBACK_NEXT).forEach((w) => push(w.toLowerCase(), 'next'));
      return out;
    }

    const vocab = this.vocabulary();
    const completions = vocab
      .filter((w) => w.startsWith(lower) && w !== lower)
      .map((w) => ({ w, s: this.score(w, prevWord, nextList) }))
      .sort((a, b) => b.s - a.s)
      .map((c) => c.w);
    const typedIsWord = ENGLISH_RANKS.has(lower) || lower === 'i' || (this.options.hinglish && HINGLISH_RANKS.has(lower));
    // A phrase card for the typed word or the best completion (e.g. "than" → "thank you").
    const phraseRoot = [lower, ...completions.slice(0, 2)].find((w) => PHRASE_COMPLETIONS[w]);
    const phrase = phraseRoot ? PHRASE_COMPLETIONS[phraseRoot][0] : null;

    if (phrase && count >= 3) {
      if (phraseRoot === lower) push(lower, 'completion');
      completions.slice(0, count - 1 - out.length).forEach((w) => push(w, 'completion'));
      if (out.length < count - 1 && typedIsWord) push(lower, 'completion');
      push(phrase, 'phrase');
      completions.forEach((w) => push(w, 'completion'));
    } else {
      if (typedIsWord && completions.length) push(lower, 'completion');
      completions.forEach((w) => push(w, 'completion'));
    }

    if (out.length < count && lower.length >= 3) {
      const maxD = lower.length >= 6 ? 2 : 1;
      vocab
        .map((w) => ({ w, d: editDistance(lower, w.slice(0, Math.max(lower.length, Math.min(w.length, lower.length + 1))), maxD) }))
        .filter((c) => c.d <= maxD && c.w !== lower)
        .sort((a, b) => a.d - b.d || this.score(b.w, prevWord, nextList) - this.score(a.w, prevWord, nextList))
        .forEach((c) => push(c.w, 'spelling'));
    }
    return out;
  }

  /** Record a completed word (and its predecessor) for personalisation. */
  learn(word: string, prev: string | null) {
    if (!this.options.personalization) return;
    // Phrases are learned word by word.
    const parts = word.trim().split(/\s+/);
    if (parts.length > 1) {
      parts.forEach((p, i) => this.learn(p, i === 0 ? prev : parts[i - 1]));
      return;
    }
    const w = word.toLowerCase().replace(/[^a-z']/g, '');
    if (w.length < 2) return;
    this.user.unigrams[w] = (this.user.unigrams[w] ?? 0) + 1;
    if (prev) {
      const key = `${prev.toLowerCase()} ${w}`;
      this.user.bigrams[key] = (this.user.bigrams[key] ?? 0) + 1;
    }
    this.prune();
  }

  /**
   * Call on every text change: when the text has just completed a word
   * (followed by a space or punctuation), that word is learned once.
   */
  observe(prevText: string, nextText: string) {
    if (nextText.length !== prevText.length + 1 && !(nextText.length > prevText.length && /\s$/.test(nextText))) return;
    if (!/[\s.,!?]$/.test(nextText)) return;
    const body = nextText.slice(0, -1);
    const m = /([A-Za-z']+)$/.exec(body);
    if (!m) return;
    const before = body.slice(0, body.length - m[1].length);
    const prev = /([A-Za-z']+)[^A-Za-z']*$/.exec(before);
    this.learn(m[1], prev ? prev[1] : null);
  }

  private prune() {
    const cap = (rec: Record<string, number>, max: number) => {
      const entries = Object.entries(rec);
      if (entries.length <= max) return rec;
      return Object.fromEntries(entries.sort((a, b) => b[1] - a[1]).slice(0, max));
    };
    this.user.unigrams = cap(this.user.unigrams, 3000);
    this.user.bigrams = cap(this.user.bigrams, 3000);
  }
}

/** Replace the word being typed with the suggestion and add a trailing space. */
export function applySuggestion(text: string, word: string): string {
  const { start } = currentWordInfo(text);
  const head = text.slice(0, start);
  const needsSpace = head.length > 0 && !/\s$/.test(head) && !/[([{"']$/.test(head);
  return `${head}${needsSpace ? ' ' : ''}${word} `;
}

const LEXICON_KEY = 'eyechat.lexicon.v1';

export function loadUserLexicon(): UserLexicon {
  try {
    const raw = localStorage.getItem(LEXICON_KEY);
    const v = raw ? JSON.parse(raw) : null;
    if (v && typeof v === 'object' && v.unigrams && v.bigrams) return v as UserLexicon;
  } catch {
    /* ignore */
  }
  return { unigrams: {}, bigrams: {} };
}

export function saveUserLexicon(lex: UserLexicon) {
  try {
    localStorage.setItem(LEXICON_KEY, JSON.stringify(lex));
  } catch {
    /* ignore */
  }
}

export function clearUserLexicon() {
  try {
    localStorage.removeItem(LEXICON_KEY);
  } catch {
    /* ignore */
  }
}
