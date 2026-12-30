/**
 * One coordinate system (V4 spec §4).
 *
 *   Camera image   normalised [0,1]², x to the right of the RAW (un-mirrored)
 *                  camera image. Landmarks, eye features and head pose live
 *                  here. Nothing in the gaze maths is ever mirrored.
 *   Screen         CSS viewport pixels: the space of getBoundingClientRect()
 *                  and of position:fixed elements. Calibration targets, gaze
 *                  predictions, key rectangles and the cursor all live here.
 *                  Calibration/correction models are fitted in normalised
 *                  screen units (CSS px ÷ viewport size) and converted with
 *                  the helpers below.
 *   Canvas         backing-store pixels = CSS px × devicePixelRatio, used only
 *                  for drawing.
 *   Preview        the camera preview is mirrored exactly once, by CSS, for
 *                  the video and its overlay together (global.css).
 *
 * Browser zoom changes CSS px per device px but not this maths: every quantity
 * is read in CSS px at the time it is used, so nothing is scaled twice.
 */
export interface Pt {
  x: number;
  y: number;
}
export interface Size {
  width: number;
  height: number;
}
export interface RectLike {
  left: number;
  top: number;
  width: number;
  height: number;
}

/**
 * The layout viewport in CSS px — the box that position:fixed percentages and
 * getBoundingClientRect() refer to. (window.innerWidth also counts a visible
 * scrollbar, which would shift every target by up to its width.)
 */
export function viewportSize(): Size {
  const d = typeof document !== 'undefined' ? document.documentElement : null;
  const width = d?.clientWidth || (typeof window !== 'undefined' ? window.innerWidth : 0);
  const height = d?.clientHeight || (typeof window !== 'undefined' ? window.innerHeight : 0);
  return { width, height };
}

export const normToViewport = (p: Pt, vp: Size): Pt => ({ x: p.x * vp.width, y: p.y * vp.height });
export const viewportToNorm = (p: Pt, vp: Size): Pt => ({ x: p.x / vp.width, y: p.y / vp.height });

export const rectCenter = (r: RectLike): Pt => ({ x: r.left + r.width / 2, y: r.top + r.height / 2 });

export function rectContains(r: RectLike, p: Pt, inset = 0): boolean {
  return p.x >= r.left + inset && p.x <= r.left + r.width - inset && p.y >= r.top + inset && p.y <= r.top + r.height - inset;
}

/** Normalised position of a point inside a rect: (0,0) top-left … (1,1) bottom-right. */
export const withinRect = (r: RectLike, p: Pt): Pt => ({ x: (p.x - r.left) / r.width, y: (p.y - r.top) / r.height });

/** Raw camera-normalised x → x as seen in the mirrored preview (for anything drawn outside the mirrored canvas). */
export const mirrorX = (x: number) => 1 - x;

/** Canvas backing-store size for a CSS size (DPR applies to canvases only). */
export function canvasBackingSize(css: Size, dpr: number): Size {
  const r = Math.max(dpr || 1, 1);
  return { width: Math.round(css.width * r), height: Math.round(css.height * r) };
}
