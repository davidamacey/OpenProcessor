/** The geometry of the viewer's filmstrip: how many tiles fill the strip and how much empty
 *  space keeps the open photo centred when the list ends before the strip does. */

/** Width of a tile (`w-20`) and the gap between tiles (`gap-2`), in pixels. */
export const FILMSTRIP_TILE = 80;
export const FILMSTRIP_GAP = 8;

/** How many tiles fit in `width` pixels: odd, so the open photo has the same count each side. */
export function tilesThatFit(width: number): number {
  const fit = Math.max(
    1,
    Math.floor((width + FILMSTRIP_GAP) / (FILMSTRIP_TILE + FILMSTRIP_GAP)),
  );
  return fit % 2 === 0 ? fit - 1 : fit;
}

/** The neighbours each side of the open photo in a strip of `count` tiles. */
export function reachForCount(count: number): number {
  return (count - 1) / 2;
}

/** Empty tiles to put before and after a strip that holds `before` and `after` real neighbours,
 *  so the open photo sits in the middle of `reach` slots each side. */
export function stripPadding(
  before: number,
  after: number,
  reach: number,
): { start: number; end: number } {
  return { start: Math.max(0, reach - before), end: Math.max(0, reach - after) };
}
