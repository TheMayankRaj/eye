import { describe, expect, it } from 'vitest';
import { failureStage, keyAt, promptOrder, recommendKeyboard, summarise, type LabKey, type LabTrial } from '../src/benchmark/gazeLabAnalysis';
import { keyboardRects } from './typingSim';
import { rng } from './helpers';

const vp = { width: 1440, height: 900 };
const keys: LabKey[] = keyboardRects(vp)
  .filter((r) => /^kb-char-(9[7-9]|1[01]\d|12[0-2])$/.test(r.id)) // the 26 letters (three QWERTY rows)
  .map((r) => ({ id: r.id, label: String.fromCodePoint(Number(r.id.slice(8))).toUpperCase(), left: r.left, top: r.top, width: r.width, height: r.height }));
const byLabel = (l: string) => keys.find((k) => k.label === l)!;
const c = (k: LabKey) => ({ x: k.left + k.width / 2, y: k.top + k.height / 2 });

function trial(target: LabKey, gaze: { x: number; y: number }, committed: string | null, highlighted?: string | null): LabTrial {
  const id = keyAt(keys, gaze);
  return { target, raw: gaze, filtered: gaze, rawKey: id, filteredKey: id, highlighted: highlighted === undefined ? id : highlighted, committed, ms: 1500, blinks: 0 };
}

describe('Gaze Lab analysis', () => {
  it('locates the stage at which a prompt failed', () => {
    const g = byLabel('G');
    const h = byLabel('H');
    expect(failureStage(trial(g, c(g), g.id))).toBe('ok');
    expect(failureStage(trial(g, c(h), h.id))).toBe('estimation');
    expect(failureStage(trial(g, c(g), h.id, h.id))).toBe('selection');
    expect(failureStage(trial(g, c(g), h.id, g.id))).toBe('dwell');
    expect(failureStage(trial(g, c(g), null))).toBe('no-commit');
    const filtered: LabTrial = { ...trial(g, c(g), h.id), filteredKey: h.id };
    expect(failureStage(filtered)).toBe('filtering');
  });

  it('detects a mirrored (inverted) horizontal axis from the trials', () => {
    const trials = keys.map((k) => {
      const p = { x: vp.width - c(k).x, y: c(k).y }; // mirrored estimate
      return trial(k, p, keyAt(keys, p));
    });
    const s = summarise(trials, keys);
    expect(s.x!.verdict).toBe('inverted');
    expect(s.y!.verdict).toBe('ok');
  });

  it('reports a vertical bias per row and a compressed axis', () => {
    const trials = keys.map((k) => {
      const mid = c(byLabel('G')).y; // compress about the middle letter row
      const p = { x: c(k).x, y: mid + (c(k).y - mid) * 0.5 + 10 };
      return trial(k, p, keyAt(keys, p));
    });
    const s = summarise(trials, keys);
    expect(s.y!.verdict).toBe('compressed');
    expect(keys.length).toBe(26);
    expect(s.rows.length).toBe(3);
    expect(s.rows[0].dy).toBeGreaterThan(0); // top row estimated too low
    expect(s.rows[2].dy).toBeLessThan(0); // bottom row estimated too high
  });

  it('counts wrong, neighbour and missed commits and recommends a keyboard from them', () => {
    const r = rng(2);
    const good = keys.map((k) => trial(k, c(k), k.id));
    expect(recommendKeyboard(summarise(good, keys)).mode).toBe('direct');
    const bad = keys.map((k, i) => {
      const below = keys.find((x) => Math.abs(c(x).x - c(k).x) < k.width && c(x).y > c(k).y + 10);
      if (i % 3 === 0 && below) return trial(k, c(below), below.id);
      return trial(k, c(k), r() < 0.2 ? null : k.id);
    });
    const s = summarise(bad, keys);
    expect(s.wrongCommits).toBeGreaterThan(0);
    expect(s.neighbourErrors).toBe(s.wrongCommits);
    const advice = recommendKeyboard(s);
    expect(advice.mode).not.toBe('direct');
    expect(['recalibrate', 'larger-keys', 'larger-display']).toContain(advice.mode); // never alphabet groups in V5
    console.log('gazeLab bad-run advice:', advice.mode);
  });

  it('prompts every letter once per repetition, in random order, never twice in a row', () => {
    const letters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split('');
    const order = promptOrder(letters, 3, rng(7));
    expect(order.length).toBe(78);
    for (const l of letters) expect(order.filter((x) => x === l).length).toBe(3);
    for (let i = 1; i < order.length; i++) expect(order[i]).not.toBe(order[i - 1]);
  });
});
