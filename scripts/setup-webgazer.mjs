// OPTIONAL: enables Engine B (WebGazer) for the Gaze Lab engine comparison.
//
// WebGazer is licensed GPL-3.0-or-later (with an LGPL option for small
// companies). EyeChat does not bundle or depend on it. This script only copies
// a copy that YOU installed (`npm install --no-save webgazer`) into
// public/vendor/webgazer/ so the browser can load it locally. If you
// distribute a build that includes these files, the GPL applies to it.
import { cpSync, existsSync, mkdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const src = join(root, 'node_modules', 'webgazer', 'dist');
const dst = join(root, 'public', 'vendor', 'webgazer');

if (!existsSync(join(src, 'webgazer.js'))) {
  console.error('[eyechat] WebGazer is not installed. Install it first (GPL-3.0-or-later):\n  npm install --no-save webgazer\n  npm run setup-webgazer');
  process.exit(1);
}
mkdirSync(dst, { recursive: true });
cpSync(join(src, 'webgazer.js'), join(dst, 'webgazer.js'));
if (existsSync(join(src, 'mediapipe'))) cpSync(join(src, 'mediapipe'), join(dst, 'mediapipe'), { recursive: true });
console.log('[eyechat] WebGazer copied to public/vendor/webgazer/ (GPL-3.0-or-later). Remove that folder to disable Engine B.');
