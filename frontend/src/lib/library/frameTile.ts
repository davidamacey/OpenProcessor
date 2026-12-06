import type { FrameTile } from '$contracts/ts/libraryWire';

/**
 * CSS that shows one storyboard tile of its sheet: the sheet is scaled so one tile fills the box, and
 * the box is moved to the tile's place on it (a percentage position is relative to the room the sheet
 * has left over, so it is the tile's offset over the sheet's size less one tile).
 */
export function frameTileStyle(frame: FrameTile, sheetUrl: string): string {
  const room = (sheet: number, tile: number) => sheet - tile;
  const place = (at: number, sheet: number, tile: number) =>
    room(sheet, tile) > 0 ? (at / room(sheet, tile)) * 100 : 0;
  return [
    `background-image:url("${sheetUrl}")`,
    `background-size:${(frame.sheet_w / frame.w) * 100}% ${(frame.sheet_h / frame.h) * 100}%`,
    `background-position:${place(frame.x, frame.sheet_w, frame.w)}% ${place(frame.y, frame.sheet_h, frame.h)}%`,
    `aspect-ratio:${frame.w} / ${frame.h}`,
  ].join(';');
}
