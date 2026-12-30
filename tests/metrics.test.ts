import { describe, expect, it } from 'vitest';
import { align, fixationMetrics, qwertyAdjacent, typingMetrics } from '../src/benchmark/metrics';

describe('fixationMetrics', () => {
  const target = { x: 500, y: 400 };
  it('computes error, stability, hit rate and ignores blinks', () => {
    const recs = [
      ...Array.from({ length: 30 }, (_, i) => ({ t: i * 33, point: { x: 510 + (i % 2) * 4, y: 400 }, status: 'ok', yaw: 0.1 * Math.sin(i), tz: -55 })),
      { t: 1000, point: null, status: 'blink' },
    ];
    const m = fixationMetrics(recs, target, { w: 60, h: 60 }, 1000);
    expect(m.samples).toBe(31);
    expect(m.validFraction).toBeCloseTo(30 / 31);
    expect(m.meanErrorPx).toBeCloseTo(12, 0);
    expect(m.stabilityPx).toBeCloseTo(2, 0);
    expect(m.hitRate).toBe(1);
    expect(m.normalizedErrorPct).toBeCloseTo(1.2, 1);
    expect(m.yawRangeDeg).toBeGreaterThan(5);
  });

  it('measures drift between the first and last second', () => {
    const recs = Array.from({ length: 90 }, (_, i) => ({ t: i * 33, point: { x: 500 + i, y: 400 }, status: 'ok' }));
    expect(fixationMetrics(recs, target, { w: 60, h: 60 }, 1000).driftPx).toBeGreaterThan(50);
  });
});

describe('typingMetrics', () => {
  it('aligns texts and counts substitutions, insertions and deletions', () => {
    const a = align('hello', 'hrllo');
    expect(a.distance).toBe(1);
    expect(a.substitutions).toEqual([['e', 'r']]);
    expect(align('help', 'hep').deletions).toBe(1);
    expect(align('hi', 'hii').insertions).toBe(1);
  });

  it('knows QWERTY neighbours', () => {
    expect(qwertyAdjacent('e', 'r')).toBe(true);
    expect(qwertyAdjacent('e', 'p')).toBe(false);
  });

  it('reports accuracy, adjacent-key errors (incl. corrected ones) and speed', () => {
    const events = [
      { t: 0, key: 'char:h' },
      { t: 1000, key: 'char:r' },
      { t: 2000, key: 'backspace', removedChar: 'r', removedIndex: 1 },
      { t: 3000, key: 'char:e' },
      { t: 4000, key: 'char:l' },
      { t: 5000, key: 'char:l' },
      { t: 6000, key: 'char:o' },
    ];
    const m = typingMetrics('hello', 'hello', events);
    expect(m.characterAccuracy).toBe(1);
    expect(m.corrections).toBe(1);
    expect(m.adjacentKeyErrors).toBe(1);
    expect(m.durationSec).toBe(6);
    expect(m.charsPerMinute).toBeCloseTo(50);
    expect(m.wordsPerMinute).toBeCloseTo(10);
  });

  it('counts non-text selections as accidental activations', () => {
    const m = typingMetrics('hi', 'hi', [
      { t: 0, key: 'char:h' },
      { t: 500, key: 'settings' },
      { t: 1000, key: 'char:i' },
    ]);
    expect(m.accidentalActivations).toBe(1);
  });
});
