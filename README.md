# EyeChat: Gaze-Based Communication in the Browser

[Open EyeChat](https://themayankraj.github.io/eye/) · [Run locally](#1-quick-start)

EyeChat lets a person type and speak messages **using only their eyes**, with nothing more than a standard laptop webcam. A computer-vision model finds the face and irises in every video frame. A short personal calibration then maps eye and head movement to the screen. A key is typed when the user keeps looking at it for a moment (*dwell selection*).

All processing happens **locally in the browser**. Camera frames are never recorded or uploaded. There is no server, no account, no LLM and no paid API.

> **Important:** EyeChat is an **experimental accessibility prototype**, not a clinically validated assistive device. Webcam eye tracking is approximate. It is neither pixel-accurate nor comparable to infrared eye trackers. Every accuracy number in the app is measured, never assumed.

## What is new in V5.1: accuracy fixes driven by a real calibration report

A real session reported: calibration 22.8 s with 13 targets, 3/5 check keys hit, a typical error of 71 px, keys only 139×52 px, an engine report of "A 234 px, B 209 px", and J and X missed. V5.1 traces each of these to a cause, fixes it, and measures the result. **Real-webcam accuracy after the fix has not been measured yet.** The numbers below come from layout measurements in a real browser and from the synthetic simulator. Use the recorder (below) to measure your own data.

### Root causes found

| # | Symptom | Cause (measured) |
|---|---|---|
| 1 | Keys were 52 px tall | The camera panel, flow notices and composer took vertical space from the keyboard. At 1512×860 the keys were 72 px tall with the camera on and 102 px with it off. The diagnostics panel also covered the right-hand keys. |
| 2 | Calibration took 22.8 s / 13 targets | Keyboard mode ran two refinement rounds. Each added targets and re-validated, but did not fix the keys. |
| 3 | "A 234 px, B 209 px" vs. 71 px real | The engine choice and the report used leave-one-target-out error. With about 5 corner targets that measures **extrapolation** outside the calibrated area, not error on the keys. |
| 4 | Systematic key offsets (J, X…) | The gaze models were fitted with one regression row per webcam frame. Landmark noise sits in the regressors, so the fit is biased towards the centre ("regression dilution"). In the simulator, a noisy subject calibrated on noisy frames had 37–57 px error even when tested on clean frames. Calibrated on clean frames and tested on noisy frames, the error was 12 px. With no noise at all it was 2 px. |
| 5 | Report numbers did not match the final model | Re-validated keys kept predictions from the model that existed before refinement. |

### Fixes

- **Layout.** A fixed-height top band holds the composer, actions and camera thumbnail (`--band-h: clamp(60px, 9dvh, 96px)`), and the keyboard takes all remaining height. Notices overlay only the message area. Diagnostics dock in their own right-hand column, so they never cover keys. Key heights measured in headless Chrome, with the camera on:

  | Window | V5.0 (camera on) | V5.1 |
  |---|---:|---:|
  | 1512×860 | 72 px | **114 px** (139 px wide) |
  | 1440×900 | — | 120 px |
  | 1280×720 | — | 90 px |
  | 1920×1080 | — | 151 px |
  | 1024×640 | — | 76 px (below the 90 px goal) |

  Every key, suggestion card and action stays visible in all 23 window and option combinations tested.
- **Calibration** has 5 fit targets, a head sweep, 5 check keys and **at most one** refinement round (≤ 4 extra targets). It takes about 9–15 s in simulation, against 22.8 s before.
- **Robust fitting** (`src/calibration/aggregateFrames.ts`). Each fixation target is reduced to one component-wise **median** row, and head-sweep frames are reduced in groups of 4. This rejects outlier frames and cuts the per-row noise. Groups are split by the engine-B pose variant.
- **Engine A/B is chosen on the check keys.** Each engine's median error is measured on the keys. Engine B is used only if it is at least 10 % better (`ENGINE_B_MARGIN`). The report now shows these key errors, plus the horizontal and vertical error separately.
- Final check-key predictions are recomputed with the final model.
- **Calibration recorder.** *Calibration report → Export calibration recording* saves the extracted features only (no images, no face mesh) as JSON. `npm run replay -- file.json` re-fits several variants offline and scores them on the recorded check keys and by leave-one-key-out.
- *Settings → Developer → Show gaze hitboxes* draws every gaze target's hitbox.

### Measured before/after (synthetic; `npm run benchmark`, section 3b)

The same simulated sessions are scored on all 43 keys and cards, 3 seeds per subject. Only the fitting method changes.

| Subject | Keys hit, per-frame (V5.0) | Keys hit, aggregates (V5.1) | Mean error |
|---|---:|---:|---:|
| A (low noise) | 129/129 | 128/129 | 16 → 16 px |
| B (typical, head offset) | 126/129 | 127/129 | 32 → 26 px |
| C (high noise, close) | 127/129 | 122/129 | 28 → 28 px |
| B + systematic distortion | 124/129 | 120/129 | 32 → 30 px |
| D (noisy landmarks) | 56/129 | 71/129 | 74 → 67 px |
| E (very noisy landmarks) | 25/129 | 37/129 | 131 → 106 px |
| **Total** | **587/774** | **605/774** | |

The gain is concentrated in the noisy subjects, which resemble the real report. Two lower-noise subjects lose a few keys. Things tried and **not** adopted, because they measured no better: 9 fit targets instead of 5 (74.3 % vs 75.5 % of keys), refitting with the check keys included, a shorter 500 ms collection per target, and choosing per user between the per-frame and aggregated fits. A 1.5 s collection per target helped (79.5 %) but made calibration about 18 s long.

### Remaining limitations

- The 15–25 px and 95 % goals are not reached for noisy subjects in simulation. Subject E still hits only 37 of 129 keys. A webcam cannot guarantee them.
- Accuracy on real webcams after these fixes is **unmeasured**. Please export a recording.
- Windows smaller than about 1280×720 give keys under 90 px.

### Manual webcam test

1. Run `npm run dev`, open the app, turn on the camera and run the calibration. Sit about 50–70 cm away, with your face evenly lit.
2. Read the quality report: the check keys hit, the horizontal and vertical error, and the engine line. Then click **Export calibration recording**.
3. Run `npm run replay -- ~/Downloads/eyechat-calibration-*.json`. The report is written to `benchmark-results/replay-<name>.md`.
4. Open *Gaze Lab* and run Letters and Phrases. Repeat with your head turned slightly, closer or further away, and in dimmer light.

## What is new in V5: one full keyboard, looked at directly

V5 has one way to type: **look at a key on a full keyboard that is always on screen.** Alphabet groups, two-stage typing, keyboard layers and key zoom are gone. All 26 letters, the digits 0–9, Shift, Space, Delete (Backspace), Enter, `,` `?` `.`, Speak and three word suggestions are visible at all times. V4, V3, V2 and V1 remain selectable in *Settings → Advanced tracking → Tracking engine* for comparison.

### Defects confirmed and fixed

| # | Defect (found in) | Effect | V5 fix |
|---|---|---|---|
| 1 | Gaze predictions were **clamped to the screen edge** (V4 pipeline) | Looking below the screen produced a point on the bottom row, which could select Space, Enter or Speak | No clamping. Off-screen gaze has status `off-screen` and selects nothing (`tests/v5.test.ts`) |
| 2 | Keys were **hidden behind layers, groups and zoom** (V4 numbers/symbols layers, Precision group keyboard, keyboard zoom) | Not every key was reachable by a direct look | One full 5-row keyboard. The layer, group and zoom code is deleted |
| 3 | Keyboard **calibration refinement silently did nothing** when the weak validation key was in a short row (the 3 suggestion cards) | A failed region was never re-measured | Refinement takes unused keys from neighbouring rows (`refinementKeys`, `tests/v4.test.ts`) |
| 4 | Cooldown after a commit was 350 ms | Outside the 150–250 ms the spec asks for | 200 ms for V5 (`V5_COOLDOWN_MS`); V4 keeps 350 ms |
| 5 | **Engine B could not load under `npm run dev`** (found in the V5 browser smoke test) | Vite's dev server refuses `import()` of files in `public/`, so ONNX Runtime failed with "no available backend" | The ORT path is given as an absolute URL (`appearanceGaze.ts`). Production builds were not affected |
| 6 | The **message text was clipped**: cut through the middle at 1440×900, 0 px tall at 1280×720 (mouse mode), and it never scrolled | The user could not see what they typed | The composer keeps at least one visible line (the keyboard yields those pixels on short screens), sizes its text from its own height and scrolls to the latest line |
| 7 | **"Larger keys" made keys narrower**: it widened the gaps from 10 to 17 px | The setting the Gaze Lab recommends for high error shrank the targets at 1440×900 | Gaps stay 10 px; Larger keys only adds height (letter key 131×107 → 131×110 px at 1440×900, 179×130 → 179×143 px at 1920×1080) |
| 8 | Space after `.` `,` `?` `!` typed a second space | Typing ". " gave a double space | After punctuation a space is inserted automatically, and a Space look right after it is ignored |

The V4 coordinate checks (one CSS-px space, rects from `getBoundingClientRect`, a single mirror for the preview only, DPR applied to canvases only) still pass. V5 adds tests showing that zoom (DPR change), resize and camera-resolution changes invalidate a saved calibration.

### Layout (V5 spec §13)

```
[ suggestion 1 ][ suggestion 2 ][ suggestion 3 ]
 1  2  3  4  5  6  7  8  9  0
 Q  W  E  R  T  Y  U  I  O  P
   A  S  D  F  G  H  J  K  L
 Shift  Z  X  C  V  B  N  M  Delete
 ,  ?  [       Space       ]  .  Enter  Speak
```

The keyboard takes 64 % of the window height (70 % with *Larger keys*), with a 300 px minimum. These sizes were measured in Chrome, letter key in CSS px:

| Window | Keyboard share | Letter key | Suggestion card |
|---|---:|---:|---:|
| 1920×1080 | 64 % | 179×130 | 621×92 |
| 1440×900 (DPR 1 and DPR 2) | 64 % | 131×107 | 461×77 |
| 1280×720 | 59 % (the composer keeps one line) | 115×77 | 408×61 |

In the old V4 layout a letter key was 124×84 px at 1440×900. If the Gaze Lab measures an error larger than the keys, EyeChat recommends **a larger display** (or sitting closer and better light). It never falls back to groups.

### Gaze engines (V5 spec §3)

- **Engine A (geometric, default):** the V4 landmark and head-pose model with a regularised personal mapping. Off-screen predictions are no longer clamped.
- **Engine B (appearance, optional, "auto"):** Intel Open Model Zoo `gaze-estimation-adas-0002` (Apache-2.0; ONNX conversion by PINTO0309; licence and notice in `public/models/gaze-estimation-adas-0002/`). It is a 7.5 MB model run locally through ONNX Runtime Web (MIT) on WASM.
  - **Input:** two 60×60 eye crops, built from MediaPipe eye corners with roll alignment, bilinear sampling and BGR planes. Blurred, occluded and glare crops are rejected.
  - **Output:** a gaze direction. EyeChat projects it to the screen and learns the personal mapping during calibration.
  - **Choice of engine:** it is used **only if it beats every landmark model by more than 5 % in held-out (leave-one-target-out) calibration error**. Otherwise it is unloaded and costs nothing.
  - **Pose convention:** the model's head-pose sign convention is not documented in a form that could be checked here. Calibration therefore tries 5 conventions and keeps the one with the lowest held-out error.
  - **Rejected models:** MobileGaze and L2CS-Net were not used: their code is MIT, but the weights are trained on Gaze360 / MPIIFaceGaze, which are non-commercial.
- **Engine C (WebGazer, optional, GPL):** comparison only, in Gaze Lab → Engines.

*Settings → Advanced tracking → Gaze estimation* switches between `auto` (A or B, whichever validates better) and `landmarks only`.

**Engine B measurements** (headless Chrome 158, Apple M4 Pro, WASM, 1 thread, 1280×720 video made from a still portrait):
- **Timing:** model load 36 ms from cache; inference **median 4.6 ms, p95 5.4 ms** per frame; MediaPipe landmarks about 11.5 ms on the CPU delegate.
- **Output check:** for a face looking into the camera the output stayed within about 3° of straight ahead, unmirrored, mirrored and rolled ±15°. That checks the crop and roll handling. It **cannot** verify the horizontal sign or the head-pose convention, which need a person looking at known targets: the calibration does exactly that.

### Calibration (V5 spec §6)

The full keyboard stays visible and stationary. The 5 fit targets are the corners and centre of the interactive area: both ends of the suggestion row, the middle key of the middle letter row, and the two ends of the bottom row. Per target there is 250–350 ms of settling and then 400–600 ms of collection, with blink frames rejected. One other key per row (including a suggestion card) is then validated. Weak regions get up to 2 more keys each, from the same row or a neighbouring one. The mapping is ridge-regularised and chosen by held-out error.

Measured in the simulator: **8.8–9.0 s** without refinement and **11.2 s** with it. That is above the 10 s goal whenever refinement runs.

### Gaze Lab V5 (menu ⋯ → Gaze Lab)

- **Blocks:** Watch (live data), Letters A–Z plus digits, Neighbours, Distant keys, Phrases (HELLO, WORLD, GOOD MORNING, HOW ARE YOU, I NEED WATER, PLEASE HELP ME, THANK YOU), Suggestions, Engines.
- **Conditions:** head still, moving gently, blinking naturally.
- **Live data:** target, raw, filtered, candidate, highlighted and committed key, dwell state and progress, FPS, landmark and engine-B time, frame age, capture→cursor latency, head pose, blink state.
- **Comparison:** each trial is replayed through the V4 and V3 selection engines on the same gaze stream, so old and new are compared on identical data.
- **Report:**
  - intended-key accuracy, CER, median and p95 gaze error, adjacent-key confusions, accidental and missed commits, blink-caused errors and correct letters per minute;
  - a confusion matrix and the failure stage of each error (estimation, filtering, selection, dwell, no commit);
  - a recommendation: direct typing, recalibrate, larger keys, larger display, or "selection bug".
- **Storage:** results stay in this browser (last 30 runs) and can be exported as JSON.

### Measured results: synthetic only

`npm run benchmark` writes `benchmark-results/v5-keyboard.md`. It uses a simulated face, the real calibration, pipeline and selection code, and a controlled error added to the gaze, with natural blinks every ~3 s. **It measures the software, not webcam accuracy.** Letters A–Z × 3, intended-letter accuracy:

| Condition | V5 · full keyboard | V5 engine · old V4 4-row layout | V3 engine · full keyboard |
|---|---:|---:|---:|
| No added error | 100 % (0 wrong) | 97.4 % | 98.7 % (1 wrong) |
| Wander σ 20 px | 98.7 % (0 wrong) | 92.3 % | 98.7 % (1 wrong) |
| Wander σ 35 px | 76.9 % (3 wrong, 15 missed) | 47.4 % | 84.6 % (5 wrong) |
| Bias 25 px + wander 20 | 66.7 % (3 wrong, 23 missed) | 25.6 % | 83.3 % (12 wrong) |
| Bias 40 px + wander 20 | 34.6 % (1 wrong, 50 missed) | 7.7 % | 67.9 % (22 wrong) |
| Head moving ±9°/±6° + wander 20 | 96.2 % (0 wrong) | 79.5 % | 98.7 % (0 wrong) |

What this shows:
- **The full keyboard's larger keys matter most:** with the same engine, it is far more robust than the old 4-row layout.
- **Under heavy error V5 waits instead of guessing.** It commits far fewer wrong letters than V3 (1 vs 22 at a 40 px bias), but misses more. That follows the "accuracy over speed" rule. A real bias of that size calls for *Adjust* or recalibration.
- **V5 and V4 behave almost identically.** They share the classifier and dwell logic; V5 changes the cooldown and drops the clamping.
- **Other checks:**
  - 0 blink-caused errors in every run;
  - highlighted = committed key on every commit frame;
  - the simulated user never corrects mistakes, so these are worst-case sequences.
- **Calibration:** on all 43 keys and cards, keyboard calibration hit 43/43, 41/43, 43/43 and 41/43 for the four simulated subjects; the fast calibration hit 43/43, 42/43, 43/43 and 43/43. The keyboard calibration is therefore **not better** on these synthetic subjects. It is kept because it validates on real keys and refines weak rows.

### What still needs a real user and webcam

None of the following can be measured here, because there is no camera and no real eye images:
- the ≥ 95 % (goal 98 %) intended-key accuracy target;
- whether engine B beats engine A for a given person;
- real calibration time;
- head-movement compensation on vs off;
- blink thresholds;
- jitter and latency.

Run Gaze Lab → Letters, then Phrases, in each condition, and export the JSON. Known limits:
- A window resize, zoom or camera change invalidates the calibration: recalibrate.
- On a 1280×720 window the keys are 115×77 px; a larger display is recommended.
- EyeChat makes no claim of parity with commercial or iPhone eye tracking.

### Launch

```bash
git clone https://github.com/TheMayankRaj/eye.git
cd eye
npm install             # dependencies; also copies MediaPipe + ONNX Runtime WASM and fetches the models
npm run setup-assets    # only if the model download failed during install
npm run dev             # → http://localhost:5173 (Chrome or Edge)
npm run build && npm run preview   # production build → http://localhost:4173
npm test                # run all automated tests
npm run typecheck
npm run benchmark       # synthetic benchmarks → benchmark-results/v5-keyboard.md, synthetic.md
```

## What is new in V4: selection accuracy first

*(Historical: this section describes V4. V5 removed the group keyboard, keyboard layers and key zoom described here.)*

V4 fixes one complaint: **looking at a letter sometimes typed a different letter.** It adds no new features. Each change below was kept only where it measured better. V3, V2 and V1 can still be chosen in *Settings → Advanced tracking → Tracking engine*.

### Defects confirmed in V3 and fixed

| # | Defect (cause of wrong letters) | Fix in V4 |
| --- | --- | --- |
| D1 | **Sticky candidate.** Snap-to-item kept the previous key while the gaze had already moved onto its neighbour, so dwell finished on the old key. | A new classifier (`src/interaction/targetClassifier.ts`) asks for evidence before it advances. The key must reach a probability of 0.6 or more and be 3 times as likely as the runner-up. The fixation centroid must be inside the key's safe zone (80 % of its half-size), and at least 60 % of the samples must lie inside the key. Between keys, in the transition zone, nothing commits. |
| D2 | **Holding the gaze repeated a letter.** V3 typed the same letter again after a cooldown. | An explicit dwell state machine (`src/interaction/dwellStateMachine.ts`). Its states are IDLE, ACQUIRING_TARGET, STABLE_FIXATION, DWELLING, BLINK_PAUSED, LOW_CONFIDENCE, COMMITTED, COOLDOWN and TRACKING_LOST. A repeated letter needs the gaze to leave the key and come back (re-arm). The target is checked again on the commit frame, and frames older than 150 ms are rejected. |
| D3 | **Calibration validation checked width only.** It could pass while the vertical error was larger than a key row. | Keyboard calibration validates on real keys. The median prediction must fall inside the key **on both axes**. |
| D4 | **Calibration targets were at the screen corners**, far from the keys. | Keyboard calibration places targets on the keys and the action buttons (`src/calibration/keyboardCalibration.ts`). |
| D5 | **The camera overlay was not mirrored the same way as the video.** | One coordinate module (`src/utils/coordinates.ts`): CSS pixels everywhere, DPR only for canvas backing stores, and mirroring applied exactly once. |
| D6 | **Key press animations used `transform: scale`.** They moved key edges while the classifier was measuring them. | Targets animate only opacity, colour or filter. |
| D7 | **The Kalman filter overshot after saccades** (37 px at σ 8 px). That landed the cursor on the next key. | Saccade velocity damping. Overshoot falls 37 → 17 px at σ 8 and 56 → 37 px at σ 20, with the same jitter and lag. |
| D8 | **The simulator shared conventions with the code,** so a shared mirroring or axis bug could not show up in tests. | The Gaze Lab measures the real webcam, and its axis check flags inverted, compressed or expanded axes. |

### Gaze Lab (real webcam, menu ⋯ → Gaze Lab)

- **Markers.** White is the prompted target, red the raw gaze, blue the filtered gaze and green the selected key. All are drawn on a full-viewport DPR canvas in the same CSS-pixel space as the keys.
- **Data panel.**
  - target, raw, filtered and snapped positions;
  - classifier zone, evidence and σ;
  - dwell state and progress;
  - per-eye features, head pose and distance;
  - blink, confidence and frame time.
- **Dry run.** Nothing is typed while the lab is open.
- **Modes.**
  - **Watch**: live view only.
  - **Letters A–Z × N**: random order.
  - **Transitions**: Q→W, E→R, A→S, D→F, G→H, N→M.
  - **Engines**: compares the gaze engines, below.
- **Failure stage.** Each letter trial is classified by the first stage that went wrong:
  - *estimation* (raw gaze on another key);
  - *filtering*;
  - *selection* (classifier);
  - *dwell*;
  - *no commit*.
- **Run summary.** Accuracy per stage, axis slope and bias, row bias, a confusion list, and a keyboard recommendation with an **Apply** button:
  - **QWERTY**: ≥ 95 % correct and ≤ 2 % wrong;
  - **QWERTY with large keys**: ≥ 85 % correct and ≤ 5 % wrong;
  - **group keyboard**: otherwise.
- **Storage.** Runs stay on this device (localStorage, last 20). They can be exported as JSON.

### Gaze engines (V4 spec §3)

| Engine | Status |
| --- | --- |
| **A**: MediaPipe Face Landmarker + personal model | Default, bundled (Apache-2.0). |
| **B**: WebGazer (ridge regression on eye patches) | **Optional, not bundled**, because it is GPL-3.0. To enable it: `npm install --no-save webgazer && npm run setup-webgazer`. That copies it to `public/vendor/webgazer/`, which is git-ignored. It runs locally with no persistence and no mouse training. |
| **C**: Appearance CNN (iTracker, L2CS-Net, MobileGaze …) | **Not integrated.** The released weights are trained on GazeCapture, Gaze360, MPIIFaceGaze or ETH-XGaze, whose licences are research-only or non-commercial. |

*Gaze Lab → Engines* teaches engine B on 9 keys. It then validates A, B and the A+B average on 8 **other** keys. The engine with the lowest held-out error is recommended. The average is recommended only if it measures at least 5 % better than both engines. Without WebGazer installed, the same screen validates engine A on held-out keys.

### Calibration on the keyboard

- **Fit targets.** Two targets in the message and action area, the outer keys of the bottom letter row and one middle-row key, plus a short head-motion sweep.
- **Validation** on 5 other keys.
- **Refinement.** If keys fail, up to 2 rounds add targets on unused keys in the weak rows.
- **Regional correction** (affine or offset, ridge-regularised). It is kept only if leave-one-key-out error falls by at least 10 % with no fewer keys hit.
- **Head compensation** is compared on vs off (eye-only model) and kept only if it validates better. Calibration pauses while the head is out of range.
- **On failure** the report recommends the **large-target keyboard** first, with *Recalibrate* and *Use QWERTY anyway* as alternatives. Success is shown only when validation passes.

### Group keyboard (Precision mode) — removed in V5

V4 only. The group keyboard was a two-step keyboard with 6 large targets: ABCDEF · GHIJK · LMNOP · QRSTU · VWXYZ · Commands. You choose the group, then the letter. Back, Space, Delete and Speak are always present. It is the measured fallback when QWERTY fails the Gaze Lab or validation.

### Measured results: synthetic only

`npm run benchmark` writes `benchmark-results/v4-characters.md` and `benchmark-results/synthetic.md`. These use a simulated face, with a controlled residual error added to the real calibration, pipeline and selection code. **They measure the selection logic, not real webcam accuracy.** Letter keys were 124×84 px at 1440×900.

Letters A–Z × 3 in one continuous session (hit rate · wrong · missed):

| Residual gaze error | V3 QWERTY | V4 QWERTY | V4 group keyboard |
| --- | --- | --- | --- |
| none (≈ 50 px pipeline noise) | 98.7 % · 1 · 0 | 100 % · 0 · 0 | 100 % · 0 · 0 |
| wander σ 20 px | 97.4 % · 2 · 0 | 96.2 % · 1 · 2 | 100 % · 0 · 0 |
| wander σ 35 px | 83.3 % · 5 · 8 | 59.0 % · 0 · 32 | 100 % · 0 · 0 |
| bias 25 px + wander 20 | 96.2 % · 3 · 0 | 97.4 % · 0 · 2 | 100 % · 0 · 0 |
| bias 40 px (≈ ½ key) + wander 20 | 88.5 % · 8 · 1 | 66.7 % · 2 · 24 | 100 % · 0 · 0 |

How to read this table:
- **V4 trades wrong letters for missed letters.** Across all five conditions, wrong letters fell from 19 in V3 to 3 in V4. When the gaze error approaches half a key, V4 waits instead of guessing, so QWERTY becomes slow or unusable. That is when the group keyboard is the right choice.
- **The group keyboard was 100 % in every condition** but slower: 3.5–4.7 s per correct letter, against 2.1–3.3 s for V4 QWERTY.
- **V4 is slower to highlight** a key: 217–417 ms, against 183–283 ms for V3.
- **Words and blinks.** The spec words (HELLO … I NEED HELP) were 51/51 correct on both keyboards with no added error. Blink-caused errors were 0 in every V4 run.
- **Filters.** The Kalman filter with saccade damping was kept. An adaptive EMA was measured and rejected: 14.6 px jitter at σ 20 px, against 9.6 px for Kalman.
- **Keyboard vs fast calibration.** Measured on all 26 keys, keyboard calibration was **not clearly more accurate**: 26/26, 25/26, 25/26 and 23/26 keys, against 26, 24, 26 and 24 for fast calibration. It took 8.8–11.2 s against 7.3–8.0 s. Its value is that it checks real keys. Both methods passed their own checks while missing 1–3 of the 26 keys: a 5-key validation is a sample, not proof.

### What still needs real-webcam testing

None of the figures above comes from a real camera. The ≥ 95 % letter accuracy goal is **unverified on real users**. To verify it, run *Gaze Lab → Letters A–Z × 3* on the target person, lighting and laptop, then follow its recommendation. Untested in particular:
- real gaze error per key row;
- glasses and low light;
- a head that drifts during a session;
- real blink timing compared with the 300 ms grace;
- WebGazer's accuracy compared with engine A.

---

## What is new in V3

| Area | V3 |
| --- | --- |
| Calibration | **Fast calibration in ~8 s**: 5 targets (centre plus four corners) and one short head circle. Collection is adaptive and stability-gated. It is followed by 3 independent validation targets and automatic refinement of weak regions only. Success is decided by validation, never by a timer. The ~2-minute extended calibration is still available. |
| Recovery | **Adjust (2–3 s)**: a 1-dot offset correction, or 3 dots (offset plus scale) when the mapping changed. Posture changes are detected automatically. A **remembered calibration** is reused only after it passes a check, and it is invalidated when the camera, screen, scaling or window changes. |
| Gaze model | **Geometric gaze-ray model.** Eye-in-head angles are rotated by the measured head pose, positioned at the measured eye location and distance, and intersected with the screen plane. It has two personal parameters plus a small affine correction. |
| Filtering | **Adaptive Kalman filter**: real timestamps, online noise estimation, saccade detection by an innovation gate, and no jump after a blink. Benchmarked against One Euro; One Euro and EMA remain selectable. |
| Blinks | **Natural-blink guard**: early onset detection (lid openness relative to your own baseline, blink blendshapes and the speed of lid closure). It holds the pre-blink point, freezes dwell, cancels on long closure, and blinks never type. |
| Selection | **Snap to Item**: a separate interaction cursor with hysteresis, candidate lock, rejection of adjacent keys and empty areas, and waiting when the gaze is ambiguous. **Adaptive dwell** is 650 / 900 / 1350 ms by confidence, and low confidence blocks selection. Repeated letters work by default. Circular progress and an optional sound. |
| Typing aids | **Keyboard zoom** shows 3–6 enlarged keys on an ambiguous steady fixation. **3 large suggestion cards** include phrases, for example HE → HE · HELLO · HELP, THAN → THANK · THANKS · THANK YOU, and I NEED → HELP · WATER · FOOD. |
| Interface | Calm dark design (#101113 / #1C1D21 / #303136 / #F5F5F7 / #A1A1AA, mint accent #A4E8C1). Minimal header with a readiness pill, Pause, Adjust and Settings, a large composer and a large keyboard. The camera and diagnostics are collapsible and hidden by default. The green HUD look stays only in Glasses View. |
| Guidance | Face positioning guide: "Move a little closer." · "Move slightly back." · "Improve your lighting." · "Position your face in the center." · "Tracking ready." |
| Developer | Hidden developer benchmark with 10 live-webcam scenarios, comparing V3 / V2 / V1. An end-to-end synthetic benchmark covers calibration, accuracy, typing, blinks and filters. |

The previous engines are kept: **V2** and **V1 (legacy)** can be selected in *Settings → Advanced tracking → Tracking engine*, so they can be compared on the same person.

---

## Contents

1. [Quick start](#1-quick-start)
2. [Using EyeChat](#2-using-eyechat)
3. [Architecture](#3-architecture)
4. [Tracking algorithm](#4-tracking-algorithm)
5. [Calibration algorithm](#5-calibration-algorithm)
6. [Selection: Snap to Item, adaptive dwell, blinks, zoom](#6-selection-snap-to-item-adaptive-dwell-blinks-zoom)
7. [How to test head movement and blinking](#7-how-to-test-head-movement-and-blinking)
8. [Developer benchmark (real webcam)](#8-developer-benchmark-real-webcam)
9. [Automated tests and synthetic benchmark](#9-automated-tests-and-synthetic-benchmark)
10. [Measured results vs. targets](#10-measured-results-vs-targets)
11. [Features that need manual webcam testing](#11-features-that-need-manual-webcam-testing)
12. [Appearance-based gaze model: investigation](#12-appearance-based-gaze-model-investigation)
13. [Settings reference](#13-settings-reference)
14. [Troubleshooting](#14-troubleshooting)
15. [Limitations](#15-limitations)

---

## 1. Quick start

Open [EyeChat on GitHub Pages](https://themayankraj.github.io/eye/) in Chrome or Edge. Allow webcam access when you start tracking, then follow the calibration prompts.

GitHub Pages serves the root of the [`gh-pages` branch](https://github.com/TheMayankRaj/eye/tree/gh-pages). The source lives on `main`. After `npm ci`, run `npm run build:pages` to generate `dist/` for the `/eye/` path. Preview with `npm run preview -- --base=/eye/`. To publish an update, commit the contents of `dist/`, including `.nojekyll`, at the root of `gh-pages` and push that branch.

### Run locally

Requirements:
- **Node.js 20.19+ or 22.12+** (Node 24/25 also work) with npm.
- Chrome or Edge recommended.
- A webcam.

```bash
git clone https://github.com/TheMayankRaj/eye.git
cd eye
npm install            # also runs scripts/setup-assets.mjs (MediaPipe + ONNX Runtime WASM, face model, gaze model)
npm run dev            # → open http://localhost:5173 in Chrome
```

All commands:

```bash
npm run dev            # development server → http://localhost:5173
npm run typecheck      # TypeScript, strict mode
npm test               # all automated tests (Vitest)
npm run benchmark      # synthetic benchmarks → benchmark-results/v5-keyboard.md and synthetic.md
npm run build          # type-check + production build into dist/
npm run preview        # serve the production build → http://localhost:4173
npm run replay -- <recording.json>   # re-fit + score an exported calibration recording → benchmark-results/replay-<name>.md
npm run setup-assets   # re-fetch the MediaPipe model/WASM if the first download failed
```

The camera only works on `http://localhost` or over HTTPS. If the local model files are missing, MediaPipe loads from its public CDN.

## 2. Using EyeChat

1. **Start camera.** Allow access. Sit about 45–70 cm away, lit from the front, with the camera near eye level.
2. **Position.** The face guide shows one message at a time until your face is in place. Calibration then starts by itself.
3. **Follow the dot (≈ 8 s).** A single dot glides between five points and moves on as soon as enough steady samples are collected. At the centre it asks you to *slowly move your head in a small circle while keeping your eyes on the dot*. Three more dots then check accuracy on points that were not used for fitting.
4. **Result.** "Ready to type" shows the measured error in pixels and as a fraction of a key width. If validation passed, typing starts automatically after 5 s. Every button on this screen can be selected by gaze.
5. **Type.** Look at a key: the interaction cursor settles on the key and a ring fills. Blinking is safe. Suggestions sit above the keyboard. Look at **Speak** to hear the message.

Controls on the main screen:
- **Pause / Resume** (header) stops selection while tracking continues. *Resume* stays selectable by gaze, and **Ctrl/⌘ + Shift + P** toggles the pause from the keyboard.
- **Adjust** (header) is the 2–3 s quick correction, for after you have moved.
- **More (···):**
  - full calibration;
  - camera preview;
  - Glasses View;
  - mouse mode;
  - fullscreen;
  - developer tools, when enabled.
- Recalibrating, adjusting or pausing **never clears the message**.
- **Mouse mode** is an accessibility fallback (for example for a carer). It is clearly labelled and is not evidence of tracking accuracy.

## 3. Architecture

```
Webcam ─► EyeTracker (MediaPipe, rVFC, capture timestamps)
            │  478 landmarks · transformation matrix · eyeBlink blendshapes
            ▼
        eyeFeatureExtractor ─ head pose, 3D de-rotation, per-eye features, eye span, eye centres
            ▼
        GazePipeline (V3)
            per-eye quality ─► BlinkGuard (hold / freeze / cancel) ─► binocular fusion
            ─► geometric gaze-ray model ─► quick-correction ─► outlier gate
            ─► adaptive Kalman ─► fixation/saccade detector ─► out-of-range check
            ▼
        SelectionEngine (pure, no DOM)
            Snap to Item scoring ─► adaptive dwell ─► keyboard-zoom trigger ─► cursor state
            ▼
        useDwellSelection (writes to the DOM directly; React does not re-render per frame) ─► UI
```

```
src/
├── tracking/
│   ├── eyeTracker.ts            MediaPipe wrapper; requestVideoFrameCallback; FPS and inference time
│   ├── headPoseEstimator.ts     matrix layout detection/validation, Euler angles, landmark fallback
│   ├── eyeFeatureExtractor.ts   3D de-rotation, eye-local features, eye span, eye centres
│   ├── geometricGaze.ts         V3 gaze-ray model (distance from eye span, ray–screen intersection)
│   ├── gazeRegression.ts        ridge models; leave-one-target-out model and gain selection
│   ├── binocularFusion.ts       confidence-weighted fusion, validated single-eye fallback
│   ├── blinkGuard.ts            V3 natural-blink rejection
│   ├── kalmanFilter.ts          V3 adaptive constant-velocity Kalman filter
│   ├── oneEuroFilter.ts         One Euro filter + outlier gate (V2)
│   ├── fixationDetector.ts      velocity + dispersion fixation/saccade detection
│   ├── trackingConfidence.ts    per-eye quality, running medians
│   └── gazePipeline.ts          V3 / V2 / legacy V1 pipelines, PostureMonitor
├── calibration/
│   ├── calibrationEngine.ts     plans (fast / quick / precision), adaptive StepCollector, fitting
│   ├── calibrationRunner.ts     V3 state machine: calibrate → fit → validate → refine → done
│   ├── calibrationValidator.ts  quality report from independent validation targets
│   ├── quickCorrection.ts       1-/3-point offset + scale correction with safety limits
│   └── calibrationStore.ts      remembered calibration + setup fingerprint
├── interaction/selectionEngine.ts   per-frame selection logic shared by the UI and the benchmarks
├── keyboard/                    scoring (Snap to Item), adaptive dwell, keyboard zoom,
│                                word prediction + lexicon, precision keyboard
├── benchmark/metrics.ts         fixation and typing metrics
├── hooks/                       React adapters (webcam, tracking, dwell, gaze targets, speech, settings)
├── components/                  UI (Header, Calibration, FaceGuide, QuickCorrection, KeyboardZoom,
│                                WordSuggestions, SettingsPanel, TrackingDiagnostics, AccuracyLab, …)
└── App.tsx  styles/global.css
tests/                           Vitest; synthetic.ts (3D head/eye simulator), typingSim.ts (end-to-end typing)
```

High-frequency data (frames, gaze samples, cursor state) lives in refs and subscriptions. React only re-renders when a low-frequency status changes, such as *tracking ready* turning into *face not found*.

## 4. Tracking algorithm

**Features (per frame).**
- MediaPipe gives 478 landmarks and the facial transformation matrix. Head pose (yaw, pitch, roll and translation) comes from the matrix, after its layout and orthonormality are validated. If that fails, a landmark-based estimate is used.
- Landmarks are de-rotated into the head frame.
- Each eye gets:
  - eye-local iris coordinates (horizontal *h* and vertical *v*, normalised by the eye corners);
  - openness;
  - an eye-centre position;
  - a per-eye confidence.

**Geometric gaze ray (V3 default model).**
1. **Eye-in-head angles:** θx = k·(h − 0.5), θy = kv·v, where *k* and *kv* are personal eye-rotation gains.
2. **Head pose:** the angles are rotated by the measured head rotation into camera coordinates.
3. **Distance:** camera distance comes from the apparent eye span, D ≈ f · 6.0 cm / span_px with f ≈ 0.85 · image width. The 3D eye position comes from its image position and D.
4. **Ray–plane intersection:** the gaze ray is intersected with the plane of the camera (≈ the screen). This gives a point in centimetres.
5. **Screen mapping:** a small ridge-regularised affine map (inputs: ray x, ray y, openness) maps that point to the screen. It absorbs screen size, camera offset and the angle between the visual and optical axes.

Head yaw, pitch and roll, translation and distance are therefore compensated **by geometry rather than by tuned constants**. The only personal parameters are the two gains and the affine map. They are chosen by leave-one-target-out cross-validation over a small grid:
- k ∈ {1.7, 2.1, 2.5, 3.0, 3.6};
- the vertical gain is tied to k unless a separate value is ≥ 3 % better;
- λ ∈ {0.01, 0.1, 1}.

The geometric model competes under the same cross-validation with the V2 feature models (linear, polynomial, polynomial+RBF). The simplest model within 5 % of the best wins. The geometric model needs ≥ 4 targets, which is what makes 5-target calibration possible.

**Binocular fusion.**
- Each eye is predicted separately and the two are combined by confidence.
- An eye that is closed, occluded or inconsistent is dropped, and the remaining eye is used only if its own model was validated.

**Head motion outside the calibrated range.**
- Pose is compared with the range seen during calibration, plus a margin.
- If the head stays outside it for 0.8 s, selection pauses with a message instead of guessing.

**Filtering (adaptive Kalman).**
- A constant-velocity Kalman filter per axis, run on real frame timestamps.
- The measurement noise is estimated online from fixation innovations, bounded to 0.25–9 × the prior.
- When the normalised innovation exceeds a χ² gate of 16, the step is treated as a saccade. Process noise is raised for two frames and the velocity is damped at the end, which limits overshoot.
- After a blink the filter is re-seeded at the held point, so the cursor neither lags nor jumps.

**Latency and performance.**
- Each frame carries its camera capture time from `requestVideoFrameCallback` metadata.
- The selection engine measures capture → cursor-update latency, and the diagnostics panel shows it together with FPS and inference time.
- The camera defaults to 1280×720 at up to 30 fps.
- Inference runs on the main thread with the MediaPipe GPU delegate. A Web Worker was not added, because nothing measured here justifies one (see §15).

## 5. Calibration algorithm

**Fast mode (default, ≈ 8 s):**

| Step | What happens |
| --- | --- |
| Plan | 5 neutral targets: centre and four corners (x ∈ {0.1, 0.9}, y ∈ {0.12, 0.88}). Then one *head circle* at the centre (yaw ±9°, pitch ±6°), so the gains and head compensation are learned from real head motion. Then 3 validation targets that were never used for fitting. |
| Settle | The dot glides to each target. Collection starts after ≥ 200 ms, as soon as the last 4 frames are stable (span < 2.5 % of the screen), and in any case by 650 ms. |
| Collect | 400–700 ms, adaptive. A step ends once ≥ 10 good samples are collected and the minimum time has passed, or at 2.2 s. The circle step needs 22 samples and actual movement (≥ 6° yaw, ≥ 4° pitch); otherwise it asks for more movement. |
| Reject | Each frame is rejected if: no face or eyes; blink score > 0.45; openness below 72 % of the personal baseline measured during positioning; or low per-eye confidence (which includes an implausible-iris-position check). Outliers are removed per target with a median-absolute-deviation filter. |
| Fit | Model and gain selection by cross-validation (§4). |
| Validate | Each validation dot is measured with the new model. Pass: mean error ≤ max(0.55 × key width, 3.5 % of the diagonal), and no single dot worse than max(0.9 × key width, 5 % of the diagonal). |
| Refine | If validation fails, extra targets are added **only near the weak dots**, from the edge midpoints that complete a 9-point grid. The model is refitted and only the weak dots are re-validated. This is the automatic fallback to 9 points. |
| Result | Calibrated or failed, from measured validation only. Steps where the face is missing are retried (max 2) and never counted as success. |

**Extended mode** (≈ 2 min): a 16-point grid, keyboard-region targets, and separate yaw, pitch and translation sessions. Use it if fast mode reports a poor result.

**Instant recovery.**
- **Adjust (quick correction)** starts with one dot at the centre (≈ 1–1.5 s), which estimates an offset. Two more dots follow, for offset plus per-axis scale ridge-regularised toward 1 (≈ 2–3 s total), when:
  - the 1-point change is larger than 4 % of the diagonal, or
  - the posture monitor reports a distance change.

  Limits: offset ≤ 15 % of the diagonal and scale within 0.8–1.25. A change beyond these limits recommends a full calibration instead.
- **Posture monitor** compares the current pose with the calibration pose. Holding a change beyond 7° yaw, 6° pitch, 3.5 cm sideways, 3 cm vertical or 6 cm distance for 1.5 s shows *"You moved since calibrating — Adjust"*.
- **Remembered calibration** is stored locally with a setup fingerprint: camera id, video resolution, screen size, pixel ratio and window size. It is never older than 14 days. On start-up it is reused **only after** a 1–3-dot check passes (centre error ≤ 5 % of the diagonal; above 12.5 % it is discarded immediately). Otherwise it is cleared and a new calibration starts. Any fingerprint mismatch invalidates it.

## 6. Selection: Snap to Item, adaptive dwell, blinks, zoom

**Snap to Item.** Nearby targets are scored as 0.55 · proximity + 0.45 · overlap with the recent fixation, plus:
- stickiness (0.15) for the current target;
- a lock bonus that grows with dwell progress.

A key becomes the candidate only if:
- it scores ≥ 0.42;
- it beats the next key by a margin of 0.1 (adjacent-key rejection);
- the gaze is within 1.4 half-sizes of it (empty-area rejection).

Ambiguous gaze waits instead of guessing. The **interaction cursor** moves onto the candidate, while the measured gaze is never altered. Snapping can be disabled.

**Adaptive dwell:**

| Gaze state | Dwell |
| --- | --- |
| High confidence and stable | 650 ms |
| Normal | 900 ms |
| Uncertain | 1350 ms |
| Confidence < 0.45 | blocked |

Dwell only advances on confirmed fixations with fresh samples. Repeated letters are allowed by default, with a 1.5 × dwell for the repeat (HELLO, BOOK, COFFEE). A cooldown prevents double activation.

**Blinks** (the guard runs before fusion):
- **Onset** is detected early, when any of these holds:
  - openness falls below 72 % of the personal baseline;
  - openness drops faster than 2.5 baselines/s;
  - the eyeBlink blendshape exceeds 0.42.
- **Holding:** the cursor holds the last fully open point from ≤ 160 ms before onset, so the closing frames, where the iris is dragged down, never move it.
- **Short blink (≤ 300 ms, adjustable 200–600 ms):** dwell progress freezes. After 2 good open frames, dwell resumes only if the gaze is still on the same target.
- **Longer closure:** the active dwell is cancelled, selection pauses, and 350 ms of steady open eyes are needed before resuming.
- Blink time never counts toward dwell. **Blinking never types; there is no blink-to-click.**
- The lid signal follows the more open eye, so a wink or a drooping lid does not count as a blink.

**Keyboard zoom.**
- Triggers when the gaze rests steadily between letters (ambiguous for 600 ms) with no dwell in progress.
- Never triggers during saccades.
- The 3–6 nearest letters appear enlarged over the keyboard. Picking one types it; *Back* or 9 s of inactivity closes the zoom, followed by a 900 ms quiet period.
- **Typing mode:**
  - **Direct**: the QWERTY keyboard, with zoom available;
  - **Precision**: a two-step keyboard of large letter groups.

**Word prediction (offline).**
- Three large cards with stable positions. The list is frozen while you look at a card.
- Never auto-replaces text.
- Offers completions, next words and phrases. Optional Hinglish, and optional on-device learning of your words.

## 7. How to test head movement and blinking

Use a real webcam, good front light and the default V3 engine. Turn on *Settings → Advanced tracking → Developer tools*, then *More → Diagnostics*, to watch the numbers.

**Head movement:**
1. Calibrate (fast). Note the reported error.
2. Look at a letter key, for example **G**. Keep your eyes on it while you slowly turn your head about 10° left and right, then nod about 7° up and down. The interaction cursor should stay on G. Diagnostics shows the yaw and pitch change and *Posture vs calib.*
3. Lean about 10 cm closer, then back. The cursor should stay on the key. If you stay closer, the *"You moved since calibrating"* notice appears after 1.5 s. Choose **Adjust**: three dots, ≈ 3 s.
4. Turn your head far (> 25°). Selection pauses with *"outside the calibrated range"* rather than typing wrong keys.
5. For numbers, run benchmark scenarios **S2** (head movement) and **S8** (closer/farther) — §8.

**Blinking:**
1. Look at **H** and blink normally while the ring fills. The ring must **pause** (not reset) during each blink and then continue. H is typed once, and never the key below it (N).
2. Blink rapidly five times while looking at a key. Nothing extra is typed. *Blink guard* in Diagnostics counts the blinks.
3. Close your eyes for 2 s while looking at a key. The ring empties (cancelled) and the status shows *Eyes closed*. After you open your eyes, the dwell restarts from zero.
4. Wink one eye. Tracking continues with the other eye and it is not treated as a blink.
5. For numbers, run **S3** (blink while dwelling), **S4** (repeated blinks) and **S5** (extended closure).

## 8. Developer benchmark (real webcam)

Enable *Settings → Advanced tracking → Developer tools*, then open *More → Accuracy benchmark*. Every scenario runs on the live tracker, and the results stay in LocalStorage (exportable as JSON). The table compares the latest result per engine (V3 / V2 / V1) for the same calibration.

| ID | Scenario | Key metrics recorded |
| --- | --- | --- |
| S1 | Stationary head (3 targets) | mean / median px error, error ÷ key width, jitter, key hit rate, FPS, latency |
| S2 | Moderate head movement (yaw, pitch, sideways) | error per movement type, measured yaw/pitch/translation range |
| S3 | Blink while dwelling | intended key selected, wrong selections, blink-attributed selections, blinks detected |
| S4 | Repeated blinking | unintended activations, blinks detected |
| S5 | Extended eye closure | unintended activations, closures detected |
| S6 | Adjacent letters | intended-key accuracy, adjacent-key errors, CER |
| S7 | Repeated letters (HELLO GOOD BOOK COFFEE) | accuracy, missed and incorrect selections, WPM |
| S8 | Closer / farther | error, error ÷ key width, distance range |
| S9 | Sentence with suggestions (I NEED WATER) | accuracy, suggestions used, WPM |
| S10 | Temporarily out of frame | unintended activations |

Every result also records:
- FPS and median capture → cursor latency;
- blinks and closures detected;
- calibration duration and validation error;
- key width.

## 9. Automated tests and synthetic benchmark

```bash
npm test             # 182 tests across 16 files
npm run benchmark    # writes benchmark-results/synthetic.md
```

The tests cover:
- head pose and feature extraction;
- the geometric model;
- model selection;
- the fast CalibrationRunner (duration, model, validation, no success on a timer);
- the blink guard (hold, reopen, extended closure, early onset);
- the Kalman filter (jitter, saccade response, irregular timestamps);
- quick correction (offset, scale, safety limits);
- the calibration store (fingerprint invalidation, age);
- keyboard zoom (trigger rules, 3–6 keys);
- the selection engine (a blink during dwell freezes and never selects another key; an extended closure cancels);
- adaptive dwell;
- word prediction (HE / THAN / I NEED cards);
- settings migration;
- end-to-end typing of HELLO, GOOD, BOOK and COFFEE (synthetic face → real pipeline → real selection engine, with blinks).

**The synthetic benchmark** runs a simulated 3D head/eye model through the real calibration runner, pipeline and selection engine. The model includes landmark noise, per-eye angle offsets and an iris dragged downward by closing lids. It checks the *maths and interaction logic* and **does not measure real webcam accuracy**.

## 10. Measured results vs. targets

### Measured (synthetic, `npm run benchmark`, 3 simulated subjects, 1440×900, 30 fps)

**Calibration:**

| | V2 quick | V3 fast |
| --- | ---: | ---: |
| Duration (simulated clock, 200 ms eye travel per target) | 36.1 s | **7.3 – 7.8 s** |
| Validation error on unseen targets | — | 32 / 61 / 58 px (0.26 / 0.49 / 0.47 × key width) |
| Validation passed without refinement | — | 3 of 3 subjects |

**Gaze error** (mean px, raw per frame, unseen targets; key = 124 × 84 px):

| Condition | V1 | V2 (36 s calibration) | V3 (8 s calibration) |
| --- | ---: | ---: | ---: |
| Head still | 57 | 56 | 56 |
| Head turned ±10° | 184 | 56 | 59 |
| Head tilted ±7° | 98 | 55 | 56 |
| Moved sideways ±4 cm | 102 | 56 | 57 |
| Moved closer/farther ±6 cm | 97 | 73 | **57** |

**Typing simulation.** The simulated user looks at each key until something is selected and does not correct mistakes. Blinks: one every 2 s on average, 150–260 ms long, 40–100 % closure.

| Engine | HELLO GOOD BOOK COFFEE, no blinks | …with blinks | Adjacent set, with blinks | Blink-caused wrong selections | Correct WPM (words, no blinks) |
| --- | ---: | ---: | ---: | ---: | ---: |
| V1 | 100 % | 100 % | 100 % | 0 | 8.0 |
| V2 | 71.9 % ¹ | 78.9 % ¹ | 77.8 % | 0 | 2.1 |
| V3 | **100 %** | **100 %** | 98.6 % | **0** | **9.1** |

¹ V2 shipped with repeated letters off. The second L, O, F and E are counted as missed, and blinks also reset V2's dwell. V1 matches V3 on accuracy in this head-still simulation; V1's weakness is head movement (table above). Keyboard zoom never triggered here, so its benefit is **not** measured.

**Filters** (simulated noise, 600 px saccade):

| Noise σ | One Euro (V2) jitter / lag | Adaptive Kalman (V3) jitter / lag / overshoot |
| ---: | ---: | ---: |
| 8 px | 3.0 px / 132 ms | 4.6 px / 0 ms / 37 px |
| 20 px | 10.0 px / 99 ms | 9.6 px / 33 ms / 56 px |
| 35 px | 21.6 px / 99 ms | 13.3 px / 33 ms / 76 px |

The Kalman filter was chosen as the default because of its lower lag and lower jitter at realistic webcam noise. Its cost is a brief overshoot after large saccades. One Euro remains selectable.

### Targets from the specification that are **not yet measured on real users**

| Target | Status |
| --- | --- |
| Calibration 5–8 s for a real person | Synthetic 7.3–7.8 s. Real sessions add reaction time; measure with the result screen's *Calibrated in … s*. |
| Real-webcam gaze error, error ÷ key size, intended-key accuracy, adjacent errors | **Not measured.** Run S1, S2, S6 and S8. |
| No blink-induced errors in real use | Synthetic 0. Real: run S3–S5. |
| Gaze-to-display latency, 30 FPS at 720p | Measured live in Diagnostics and S1. **Not measured here** (no camera in this environment). |
| Quick correction 2–3 s | Logic tested. Real duration not measured. |
| Real-world typing speed / CER with suggestions | **Not measured.** Run S7 and S9. |

## 11. Features that need manual webcam testing

These behave correctly in unit and synthetic tests, but their real-world quality depends on camera, lighting and person:
- fast calibration duration and validation pass rate;
- the automatic start once your face is positioned;
- the head-circle step;
- the face positioning guide thresholds (distance from eye span, lighting from frame brightness, centring);
- blink-guard thresholds with real eyelids, glasses and drooping lids;
- the 300 ms grace window;
- reuse of a remembered calibration after a restart, including its validation check;
- the posture-change notice and **Adjust**;
- keyboard zoom: how often it triggers, and whether it helps;
- Snap to Item feel, auto-hide pointer and selection sound;
- FPS, inference time and capture → cursor latency on your machine;
- Glasses View, speech output, fullscreen.

## 12. Appearance-based gaze model: investigation

An appearance-based model (a CNN over eye or face crops, run as ONNX or TF.js) was considered. **It was not integrated:**
- **No basis for a fair benchmark here.** This environment has no camera and no real eye images, and the synthetic simulator produces landmarks, not pixels. The specification requires integration only if a benchmark shows an improvement; that could not be shown.
- **Licensing.** The common training sets (MPIIFaceGaze, GazeCapture, ETH-XGaze) are typically licensed for non-commercial research, which affects pretrained weights.
- **Cost.** A second network on every frame competes with MediaPipe for the same GPU or CPU budget at 30 fps. That would raise latency, which the dwell interface is sensitive to.
- **Still personal.** Even good appearance models need per-user calibration on webcams, so they would plug into the same calibration and selection stack.

*(V3 note.)* **V5 integrated an appearance model (engine B, Apache-2.0); see *Gaze engines (V5 spec §3)* at the top.** V4 revisited this decision; see **Gaze engines** in *What is new in V4*. The pipeline is ready for such a model: it would produce a per-eye gaze direction in place of the eye-in-head angle of the geometric model.

## 13. Settings reference

| Section | Settings |
| --- | --- |
| Typing | typing mode (Direct / Precision), keyboard zoom, Snap to Item, adaptive dwell (steady / normal / uncertain times) or a fixed dwell, repeat letters, selection sound, word suggestions, learn my words, Hinglish, quick phrases |
| Pointer | visibility (auto-hide / always / hidden), colour (mint / white / amber / blue), size |
| Display | keyboard size, larger keys, high contrast, reduced motion |
| Eye tracking | calibration (fast / extended), *Adjust*, recalibrate, remember calibration (+ forget), blink tolerance (grace window), input (eye / mouse) |
| Speech | voice, rate, speak quick phrases immediately |
| Advanced tracking | engine (V3 / V2 / V1), gaze filter (Kalman / One Euro / EMA) and its parameters, minimum confidence, saccade velocity, fixation dispersion, minimum fixation, camera resolution, developer tools, camera overlays |

Settings are stored in LocalStorage. Preferences saved by V2 are migrated: values left at the old defaults move to the V3 defaults, and values you chose yourself are kept.

## 14. Troubleshooting

| Problem | What to try |
| --- | --- |
| Camera permission denied | Allow the camera via the address bar, then **Retry camera**. On macOS also check *System Settings → Privacy & Security → Camera*. |
| Model fails to load | `npm run setup-assets`, check `public/models/face_landmarker.task`, reload. |
| Calibration does not start | Follow the face guide message. *Start now* skips the wait. |
| "Saved calibration not used" | The camera, screen or window changed, or the check failed. A new 8 s calibration runs. |
| Consistent offset after moving | **Adjust** (header). |
| *Outside the calibrated range* | Return toward your calibrated position, or use **Adjust** / recalibrate. Extended calibration covers more movement. |
| Neighbouring keys selected | Keep keyboard zoom on, turn on *Larger keys*, or switch to *Precision* typing. |
| Cursor feels jumpy | Raise *Expected gaze noise* (Kalman), improve front lighting, reduce glare on glasses. |
| Selection feels slow | Lower the *steady gaze* dwell once accuracy is good. |
| Low FPS | Close other camera apps or tabs, try 640×480, and enable hardware acceleration in Chrome. |

## 15. Limitations

- Webcam gaze estimation is **approximate**. Expect errors of several percent of the screen diagonal even after a good calibration. Key sizes and typing mode should follow the measured result.
- The geometric model assumes the camera sits in the screen plane (normal for laptops) and an average eye span of 6 cm. The personal affine map absorbs most of the residual error, but not all of it.
- Vertical gaze is harder than horizontal gaze, because the lids partly cover the iris.
- Inference runs on the main thread. A Web Worker was not added: MediaPipe already uses the GPU delegate, and moving it to a worker adds frame transfer. Worker vs main-thread timing has **not** been measured. Revisit this if Diagnostics shows low FPS or long inference times on slower machines.
- **No real-user validation study has been done.** The synthetic benchmark checks the maths, not real-world accuracy.
- Engine B (appearance model) has only been checked for timing and crop/roll handling on a still portrait. Its horizontal sign and head-pose convention are resolved by calibration, not verified independently.
- A change in window size, browser zoom or camera invalidates the calibration (it must be redone).
- EyeChat is a prototype and must not replace a prescribed assistive communication device.

---

*EyeChat processes video locally. It stores only preferences, optional learned word counts, an optional calibration (with its setup fingerprint) and benchmark results in your browser. It collects no personal data.*
