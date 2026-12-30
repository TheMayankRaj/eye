// Copies the MediaPipe WASM runtime out of node_modules and downloads the
// Face Landmarker model, so that all computer vision runs from local files.
// Failures are non-fatal: the app falls back to the public CDN at runtime.
import { cpSync, existsSync, mkdirSync, statSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const wasmSrc = join(root, 'node_modules', '@mediapipe', 'tasks-vision', 'wasm');
const wasmDst = join(root, 'public', 'mediapipe', 'wasm');
const modelDst = join(root, 'public', 'models', 'face_landmarker.task');
const MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

try {
  if (existsSync(wasmSrc)) {
    mkdirSync(wasmDst, { recursive: true });
    cpSync(wasmSrc, wasmDst, { recursive: true });
    console.log('[eyechat] MediaPipe WASM copied to public/mediapipe/wasm');
  } else {
    console.warn('[eyechat] MediaPipe WASM not found in node_modules (CDN fallback will be used)');
  }
} catch (err) {
  console.warn('[eyechat] Could not copy WASM files:', err.message);
}

try {
  if (existsSync(modelDst) && statSync(modelDst).size > 1_000_000) {
    console.log('[eyechat] Face Landmarker model already present');
  } else {
    console.log('[eyechat] Downloading Face Landmarker model…');
    const res = await fetch(MODEL_URL);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    mkdirSync(dirname(modelDst), { recursive: true });
    writeFileSync(modelDst, Buffer.from(await res.arrayBuffer()));
    console.log('[eyechat] Model saved to public/models/face_landmarker.task');
  }
} catch (err) {
  console.warn('[eyechat] Could not download model (CDN fallback will be used):', err.message);
}

// ---- V5 Engine B: onnxruntime-web runtime + the Apache-2.0 gaze model ----
const ortSrc = join(root, 'node_modules', 'onnxruntime-web', 'dist');
const ortDst = join(root, 'public', 'ort');
try {
  mkdirSync(ortDst, { recursive: true });
  for (const f of ['ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm']) cpSync(join(ortSrc, f), join(ortDst, f));
  console.log('[eyechat] onnxruntime-web WASM copied to public/ort');
} catch (err) {
  console.warn('[eyechat] Could not copy onnxruntime-web WASM (appearance engine unavailable):', err.message);
}

const gazeModel = join(root, 'public', 'models', 'gaze-estimation-adas-0002', 'model.onnx');
const GAZE_SHA256 = 'f8f13707401547c7c5e146ba22da1bd6ada00f47ebf347be6d97c5acfaf4c2bd';
const GAZE_URL = 'https://s3.ap-northeast-2.wasabisys.com/pinto-model-zoo/091_gaze-estimation-adas-0002/resources_new_onnx_only.tar.gz';
try {
  if (existsSync(gazeModel) && statSync(gazeModel).size === 7547333) {
    console.log('[eyechat] Appearance gaze model already present');
  } else {
    console.log('[eyechat] Downloading appearance gaze model (Apache-2.0, ~7 MB)…');
    const res = await fetch(GAZE_URL);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const { gunzipSync } = await import('node:zlib');
    const { createHash } = await import('node:crypto');
    const tar = gunzipSync(Buffer.from(await res.arrayBuffer()));
    // Minimal tar reader: find gaze_estimation_adas_0002.onnx.
    let off = 0;
    let found = null;
    while (off + 512 <= tar.length) {
      const name = tar.subarray(off, off + 100).toString('utf8').replace(/\0.*$/s, '');
      if (!name) break;
      const size = parseInt(tar.subarray(off + 124, off + 136).toString('utf8').replace(/\0.*$/s, '').trim() || '0', 8);
      if (name.endsWith('gaze_estimation_adas_0002.onnx')) found = tar.subarray(off + 512, off + 512 + size);
      off += 512 + Math.ceil(size / 512) * 512;
    }
    if (!found) throw new Error('model not found in archive');
    const sha = createHash('sha256').update(found).digest('hex');
    if (sha !== GAZE_SHA256) throw new Error(`checksum mismatch (${sha})`);
    mkdirSync(dirname(gazeModel), { recursive: true });
    writeFileSync(gazeModel, found);
    console.log('[eyechat] Appearance gaze model saved to public/models/gaze-estimation-adas-0002/model.onnx');
  }
} catch (err) {
  console.warn('[eyechat] Could not obtain the appearance gaze model (engine B unavailable):', err.message);
}
