/**
 * Recorded-data benchmark. With REPLAY_FILE=<recording.json> (npm run replay -- file)
 * it re-fits the models on a REAL calibration recording and writes
 * benchmark-results/replay-<name>.md. Without it, it checks the harness on a
 * synthetic recording (export → JSON → replay round trip).
 */
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { basename } from 'node:path';
import { describe, expect, it } from 'vitest';
import type { CalibrationRecording } from '../src/calibration/calibrationRunner';
import { replayRecording, replayReport } from '../src/benchmark/replay';
import { rng } from './helpers';
import { NEUTRAL_HEAD, simulateCalibration } from './synthetic';
import { keyboardKeysN, keyboardRects } from './typingSim';

const file = process.env.REPLAY_FILE;

describe('recorded-data benchmark (replay)', () => {
  if (file) {
    it(`replays ${file}`, { timeout: 600000 }, () => {
      const rec = JSON.parse(readFileSync(file, 'utf8')) as CalibrationRecording;
      const rows = replayRecording(rec);
      const md = replayReport(rec, rows, basename(file));
      mkdirSync('benchmark-results', { recursive: true });
      const out = `benchmark-results/replay-${basename(file).replace(/\.json$/i, '')}.md`;
      writeFileSync(out, md);
      process.stdout.write(`\n${md}\nWritten to ${out}\n`);
      expect(rows.length).toBeGreaterThan(0);
    });
    return;
  }

  it('round-trips a synthetic recording: export → JSON → re-fit → measured on the recorded check keys', { timeout: 120000 }, () => {
    const vp = { width: 1440, height: 900 };
    const keys = keyboardKeysN(vp, 'v5');
    const k = keyboardRects(vp).find((r) => r.id === 'kb-char-113')!;
    const subject = { base: NEUTRAL_HEAD, opts: { noisePx: 0.3, irisNoisePx: 0.45, lidDrag: 0.4 } };
    const run = simulateCalibration('keyboard', vp, subject, rng(7), { saccadeMs: 200, keySize: { w: k.width, h: k.height }, keys });
    const rec = JSON.parse(JSON.stringify(run.runner.exportSession())) as CalibrationRecording;
    expect(rec.format).toBe('eyechat-calibration-recording');
    expect(rec.fit.length).toBeGreaterThanOrEqual(6); // 5 targets + head sweep
    expect(rec.validation.length).toBe(5);
    expect(JSON.stringify(rec)).not.toMatch(/data:image|landmarks/); // features only
    const rows = replayRecording(rec);
    const agg = rows.find((r) => r.variant.id === 'aggregate')!;
    expect(agg.error).toBeUndefined();
    expect(agg.check!.keys).toBe(5);
    expect(agg.loko!.keys).toBeGreaterThanOrEqual(9);
    expect(agg.check!.hits).toBeGreaterThanOrEqual(4);
    expect(replayReport(rec, rows, 'synthetic')).toMatch(/Robust per-target aggregates/);
  });
});
