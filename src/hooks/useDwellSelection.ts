/**
 * Per-frame selection loop (React adapter around SelectionEngine).
 *
 * Visual feedback is written straight to the DOM (CSS variables / data
 * attributes) so React does not re-render every frame. The measured gaze is
 * never altered: Snap to Item only moves the separate interaction cursor.
 */
import { useEffect, useRef, type MutableRefObject, type RefObject } from 'react';
import { SelectionEngine, type EngineConfig, type SelectionDebug, type SelectionOutput, type SelectionSample, type TargetProvider } from '../interaction/selectionEngine';
import type { Point2 } from '../utils/gazeEstimator';
import { playSelectSound } from '../utils/sound';
import type { GazeTargetRegistry } from './useGazeTargets';
import { viewportSize } from '../utils/coordinates';

export type { SelectionDebug, SelectionSample };

export type PointerMode = 'visible' | 'auto-hide' | 'hidden';

interface Options {
  registry: GazeTargetRegistry;
  getSample: () => SelectionSample | null;
  enabled: boolean;
  /** Selection paused by the user: only pause-safe targets (Resume) can be selected. */
  paused: boolean;
  config: EngineConfig;
  cursorRef: RefObject<HTMLDivElement | null>;
  /** Large candidate preview (V4 §14): shows the key about to be typed; never moves targets. */
  previewRef?: RefObject<HTMLDivElement | null>;
  pointer: PointerMode;
  sound: boolean;
  onFocusChange?: (id: string | null) => void;
  onZoom?: (zoom: { at: Point2; ids: string[] }) => void;
  debugRef?: MutableRefObject<SelectionDebug | null>;
  /** Latest full selection output (Gaze Lab). */
  outputRef?: MutableRefObject<SelectionOutput | null>;
  /**
   * Called before a selection is executed; return true to capture it instead
   * (Gaze Lab dry run: look at letters without typing).
   */
  interceptRef?: MutableRefObject<((id: string) => boolean) | null>;
  engineRef?: MutableRefObject<SelectionEngine | null>;
}

export const SELECT_FLASH_MS = 320;

export function useDwellSelection(opts: Options) {
  const optsRef = useRef(opts);
  optsRef.current = opts;
  const engine = useRef(new SelectionEngine(opts.config));
  if (opts.engineRef) opts.engineRef.current = engine.current;

  const configKey = JSON.stringify(opts.config);
  useEffect(() => {
    engine.current.setConfig(JSON.parse(configKey) as EngineConfig);
  }, [configKey]);

  useEffect(() => {
    let raf = 0;
    let focused: HTMLElement | null = null;
    let lastFocusId: string | null = null;

    const setFocus = (el: HTMLElement | null, progress: number, state: string) => {
      if (focused !== el) {
        if (focused) {
          delete focused.dataset.gazeFocus;
          focused.style.setProperty('--dwell', '0');
        }
        focused = el;
      }
      if (el) {
        el.dataset.gazeFocus = state;
        el.style.setProperty('--dwell', progress.toFixed(3));
      }
    };

    const notifyFocus = (id: string | null) => {
      if (id !== lastFocusId) {
        lastFocusId = id;
        optsRef.current.onFocusChange?.(id);
      }
    };

    const select = (id: string) => {
      const sel = optsRef.current.registry.get(id);
      if (!sel) return;
      sel.el.classList.remove('gaze-selected');
      void sel.el.offsetWidth;
      sel.el.classList.add('gaze-selected');
      window.setTimeout(() => sel.el.classList.remove('gaze-selected'), SELECT_FLASH_MS);
      if (optsRef.current.sound) playSelectSound();
      if (optsRef.current.interceptRef?.current?.(id)) return;
      sel.onSelect();
    };

    const provider: TargetProvider = {
      nearby: (x, y, r) => optsRef.current.registry.nearby(x, y, r),
      hitTest: (x, y, cur) => optsRef.current.registry.hitTest(x, y, cur),
      dwellScale: (id) => optsRef.current.registry.get(id)?.dwellScale ?? 1,
      zoomable: (id) => !!optsRef.current.registry.get(id)?.zoomable,
      allowed: (id) => !optsRef.current.paused || !!optsRef.current.registry.get(id)?.pauseSafe,
    };

    const loop = (now: number) => {
      raf = requestAnimationFrame(loop);
      const o = optsRef.current;
      const cursor = o.cursorRef.current;
      const sample = o.enabled ? o.getSample() : null;
      const out = engine.current.update(sample, provider, viewportSize(), now);

      setFocus(o.registry.get(out.focusId)?.el ?? null, out.progress, out.focusState);
      notifyFocus(out.focusId);
      if (o.debugRef) o.debugRef.current = out.debug;
      if (o.outputRef) o.outputRef.current = out;

      const preview = o.previewRef?.current;
      if (preview) {
        const el = o.registry.get(out.focusId)?.el ?? null;
        const label = el ? (el.dataset.previewLabel ?? el.getAttribute('aria-label') ?? el.textContent ?? '').trim().slice(0, 14) : '';
        const show = !!el && !!label && out.motion !== 'saccade';
        preview.dataset.visible = show ? 'true' : 'false';
        if (show) {
          preview.dataset.state = out.focusState;
          const l = preview.querySelector<HTMLElement>('.candidate-preview__label');
          if (l && l.textContent !== label) l.textContent = label;
          preview.style.setProperty('--dwell', out.progress.toFixed(3));
        }
      }

      if (cursor) {
        const show = out.visible && out.cursor && o.pointer !== 'hidden';
        cursor.dataset.visible = show ? 'true' : 'false';
        if (show && out.cursor) {
          cursor.dataset.state = out.motion === 'paused' ? 'paused' : out.focusId ? 'focus' : 'idle';
          cursor.dataset.motion = o.pointer === 'auto-hide' ? out.motion : 'fixation';
          cursor.dataset.snapped = out.snapped ? 'true' : 'false';
          cursor.style.transform = `translate3d(${out.cursor.x}px, ${out.cursor.y}px, 0)`;
          cursor.style.setProperty('--dwell', out.progress.toFixed(3));
          const rawDot = cursor.querySelector<HTMLElement>('.gaze-cursor__raw');
          if (rawDot) {
            const r = out.raw ?? out.gaze;
            rawDot.style.transform = r ? `translate3d(${r.x - out.cursor.x}px, ${r.y - out.cursor.y}px, 0)` : 'translate3d(0,0,0)';
          }
        }
      }
      if (out.zoom) o.onZoom?.(out.zoom);
      if (out.selected) select(out.selected);
    };

    raf = requestAnimationFrame(loop);
    return () => {
      cancelAnimationFrame(raf);
      setFocus(null, 0, 'idle');
      engine.current.reset();
    };
  }, []);
}
