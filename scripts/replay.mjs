#!/usr/bin/env node
// Usage: npm run replay -- path/to/eyechat-calibration-<date>.json
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { resolve } from 'node:path';

const file = process.argv[2];
if (!file || !existsSync(file)) {
  console.error('Usage: npm run replay -- <calibration recording .json exported from the calibration report>');
  process.exit(1);
}
const r = spawnSync('npx', ['vitest', 'run', 'tests/replay.test.ts', '--silent=false'], { stdio: 'inherit', env: { ...process.env, REPLAY_FILE: resolve(file) } });
process.exit(r.status ?? 1);
