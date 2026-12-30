/**
 * Registry of gaze-selectable elements. Any element can opt in with
 * `useGazeTarget(id, onSelect)`; the dwell loop hit-tests the gaze point
 * against the topmost element under it (so overlays naturally occlude).
 */
import { createContext, useCallback, useContext, useRef } from 'react';

export interface GazeTarget {
  el: HTMLElement;
  onSelect: () => void;
  /** Dwell-time multiplier (e.g. destructive actions need a longer dwell). */
  dwellScale?: number;
  /** Letter keys can appear in the keyboard zoom view. */
  zoomable?: boolean;
  /** Still selectable while gaze selection is paused (the Resume button). */
  pauseSafe?: boolean;
}

export interface GazeTargetOptions {
  zoomable?: boolean;
  pauseSafe?: boolean;
}

export interface NearbyTarget {
  id: string;
  left: number;
  top: number;
  width: number;
  height: number;
}

export class GazeTargetRegistry {
  private targets = new Map<string, GazeTarget>();

  register(id: string, target: GazeTarget) {
    this.targets.set(id, target);
  }

  unregister(id: string, el: HTMLElement) {
    if (this.targets.get(id)?.el === el) this.targets.delete(id);
  }

  get(id: string | null): GazeTarget | undefined {
    return id ? this.targets.get(id) : undefined;
  }

  /**
   * Visible, enabled, un-occluded targets whose rectangle lies within
   * `radius` px of the point (used for key-target scoring).
   */
  nearby(x: number, y: number, radius: number): NearbyTarget[] {
    const out: NearbyTarget[] = [];
    for (const [id, t] of this.targets) {
      const el = t.el;
      if (!el.isConnected || el.getAttribute('aria-disabled') === 'true') continue;
      const r = el.getBoundingClientRect();
      if (r.width === 0 || r.height === 0) continue;
      const dx = Math.max(r.left - x, 0, x - r.right);
      const dy = Math.max(r.top - y, 0, y - r.bottom);
      if (Math.hypot(dx, dy) > radius) continue;
      const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
      if (hit && !el.contains(hit)) continue; // covered by a dialog or overlay
      out.push({ id, left: r.left, top: r.top, width: r.width, height: r.height });
    }
    return out;
  }

  /**
   * Find the target under (x, y). The currently focused target keeps focus
   * while the point stays within `stickyPx` of it (hysteresis against jitter).
   */
  hitTest(x: number, y: number, currentId: string | null, stickyPx = 14): string | null {
    const el = document.elementFromPoint(x, y) as HTMLElement | null;
    const hit = el?.closest<HTMLElement>('[data-gaze-id]');
    let id = hit?.dataset.gazeId ?? null;
    if (id && (!this.targets.has(id) || hit?.getAttribute('aria-disabled') === 'true')) id = null;
    if (currentId && id !== currentId) {
      const cur = this.targets.get(currentId);
      if (cur && cur.el.isConnected) {
        const r = cur.el.getBoundingClientRect();
        if (x >= r.left - stickyPx && x <= r.right + stickyPx && y >= r.top - stickyPx && y <= r.bottom + stickyPx) {
          if (id === null) return currentId;
        }
      }
    }
    return id;
  }
}

export const GazeRegistryContext = createContext<GazeTargetRegistry | null>(null);

export function useGazeRegistry(): GazeTargetRegistry {
  const reg = useContext(GazeRegistryContext);
  if (!reg) throw new Error('GazeRegistryContext missing');
  return reg;
}

/** Returns a ref callback that makes an element gaze-selectable. */
export function useGazeTarget<T extends HTMLElement = HTMLElement>(id: string, onSelect: () => void, dwellScale = 1, opts: GazeTargetOptions = {}) {
  const registry = useGazeRegistry();
  const onSelectRef = useRef(onSelect);
  onSelectRef.current = onSelect;
  const { zoomable = false, pauseSafe = false } = opts;
  return useCallback(
    (el: T | null) => {
      if (!el) return;
      el.dataset.gazeId = id;
      registry.register(id, { el, onSelect: () => onSelectRef.current(), dwellScale, zoomable, pauseSafe });
      return () => {
        registry.unregister(id, el);
        delete el.dataset.gazeFocus;
        el.style.removeProperty('--dwell');
      };
    },
    [id, registry, dwellScale, zoomable, pauseSafe],
  );
}
