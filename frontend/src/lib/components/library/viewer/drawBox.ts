/** The geometry of a face box drawn on a photo, in the photo's own 0 to 1 coordinates. */
export type Box = [number, number, number, number];
export interface Point {
  x: number;
  y: number;
}

/** The least side of a box, as a share of the photo; a smaller drag is a slip, not a face. */
export const MIN_SIDE = 0.02;
/** One key press moves or resizes by this share of the photo. */
export const KEY_STEP = 0.01;
/** The box the keyboard starts from: a small box in the middle of the photo. */
export const DEFAULT_BOX: Box = [0.4, 0.4, 0.6, 0.6];

const clamp = (v: number): number => Math.min(1, Math.max(0, v));

/** The box between two corners, in any order, kept inside the photo; null when a side is
 *  below the least box. */
export function boxFromPoints(a: Point, b: Point): Box | null {
  const x1 = clamp(Math.min(a.x, b.x));
  const y1 = clamp(Math.min(a.y, b.y));
  const x2 = clamp(Math.max(a.x, b.x));
  const y2 = clamp(Math.max(a.y, b.y));
  return x2 - x1 < MIN_SIDE || y2 - y1 < MIN_SIDE ? null : [x1, y1, x2, y2];
}

/** The box moved by (`dx`, `dy`), stopping at the edge of the photo with its size kept. */
export function moveBox(box: Box, dx: number, dy: number): Box {
  const [x1, y1, x2, y2] = box;
  const mx = Math.min(1 - x2, Math.max(-x1, dx));
  const my = Math.min(1 - y2, Math.max(-y1, dy));
  return [round(x1 + mx), round(y1 + my), round(x2 + mx), round(y2 + my)];
}

/** The box with its lower right corner moved by (`dw`, `dh`): never below the least box and
 *  never outside the photo. */
export function resizeBox(box: Box, dw: number, dh: number): Box {
  const [x1, y1, x2, y2] = box;
  return [
    x1,
    y1,
    round(Math.min(1, Math.max(x1 + MIN_SIDE, x2 + dw))),
    round(Math.min(1, Math.max(y1 + MIN_SIDE, y2 + dh))),
  ];
}

// Moves are sums of hundredths: keep the box free of float dust.
const round = (v: number): number => Number(v.toFixed(6));
