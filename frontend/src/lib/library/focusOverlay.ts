/**
 * The geometry and colour of the focus overlay, as plain functions: where a cell of the served grid and a
 * served region lie on the photo's rectangle, and the colour of a cell byte between the soft and the sharp
 * end of the design tokens. The server decides every number and word; this only places and paints them.
 */
import type { NormBox } from '$lib/library/zoomPan';

export interface Rgb {
  r: number;
  g: number;
  b: number;
}

export interface PxRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

/** The cell `index` (row by row from the top left) of a `cols` x `rows` grid on a `width` x `height` rectangle. */
export function cellRect(
  index: number,
  cols: number,
  rows: number,
  width: number,
  height: number,
): PxRect {
  const col = index % cols;
  const row = Math.floor(index / cols);
  const x = Math.round((col * width) / cols);
  const y = Math.round((row * height) / rows);
  return {
    x,
    y,
    width: Math.round(((col + 1) * width) / cols) - x,
    height: Math.round(((row + 1) * height) / rows) - y,
  };
}

/** A served normalized box on a `width` x `height` rectangle, clamped to it. */
export function regionRect(box: NormBox, width: number, height: number): PxRect {
  const [x1, y1, x2, y2] = box.map((v) => Math.min(1, Math.max(0, v)));
  return {
    x: x1! * width,
    y: y1! * height,
    width: (x2! - x1!) * width,
    height: (y2! - y1!) * height,
  };
}

/** `rgb(r g b)` or `rgb(r, g, b)` (what a computed colour token reads as); null for anything else. */
export function parseRgb(text: string): Rgb | null {
  const m = /^rgba?\(\s*(\d+)[\s,]+(\d+)[\s,]+(\d+)/.exec(text.trim());
  return m ? { r: Number(m[1]), g: Number(m[2]), b: Number(m[3]) } : null;
}

/** The colour of a cell byte (0 soft to 255 sharp): the soft token at 0, the sharp token at 255. */
export function rampColour(byte: number, soft: Rgb, sharp: Rgb): Rgb {
  const t = Math.min(255, Math.max(0, byte)) / 255;
  const mix = (a: number, b: number) => Math.round(a + (b - a) * t);
  return { r: mix(soft.r, sharp.r), g: mix(soft.g, sharp.g), b: mix(soft.b, sharp.b) };
}
