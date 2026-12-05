/**
 * The timeline's geometry, as pure functions: a month's justified rows (Flickr's
 * `justified-layout`, https://flickr.github.io/justified-layout/), the height a month takes before
 * its photos load (from its served count alone), where each month starts, which months and tiles
 * meet the screen, and how far to move the scroll when a month above the screen changes height.
 *
 * Every tile is absolutely positioned from these numbers (the sectioned grid of Google Photos and
 * Immich's timeline: months as sections, counts first, a section's photos only near the screen),
 * so the page holds only the tiles that meet the screen, however many photos the library has.
 */
import justifiedLayout from 'justified-layout';

export interface Box {
  top: number;
  left: number;
  width: number;
  height: number;
}

/** Space between tiles, both ways. */
export const TILE_GAP = 4;
/** A month's heading row. */
export const SECTION_HEADER = 48;
/** Space under a month before the next heading. */
export const SECTION_GAP = 24;
/** Shape assumed for a photo not loaded yet (3:2, the common camera shape). */
const ESTIMATE_ASPECT = 1.5;
/** Narrow screens get shorter rows: two photos side by side at 430 px. */
const NARROW_WIDTH = 640;

/** The row height the layout aims for at this grid width. */
export function rowHeightFor(width: number): number {
  return width < NARROW_WIDTH ? 120 : 200;
}

/** How many tiles of the assumed shape fit in one row. */
function perRow(width: number, rowHeight: number): number {
  return Math.max(
    1,
    Math.round((width + TILE_GAP) / (rowHeight * ESTIMATE_ASPECT + TILE_GAP)),
  );
}

/** The rows' height for `count` photos not loaded yet; 0 for none. */
export function estimateBodyHeight(
  count: number,
  width: number,
  rowHeight: number,
): number {
  if (count <= 0) return 0;
  const rows = Math.ceil(count / perRow(width, rowHeight));
  return rows * rowHeight + (rows - 1) * TILE_GAP;
}

/** Placeholder boxes of an unloaded month that meet `[top, bottom)` (body coordinates). */
export function estimateBoxes(
  count: number,
  width: number,
  rowHeight: number,
  top: number,
  bottom: number,
): Box[] {
  const n = perRow(width, rowHeight);
  const rows = Math.ceil(count / n);
  const tileWidth = (width - (n - 1) * TILE_GAP) / n;
  const pitch = rowHeight + TILE_GAP;
  const first = Math.max(0, Math.floor(top / pitch));
  const last = Math.min(rows, Math.ceil(bottom / pitch));
  const out: Box[] = [];
  for (let r = first; r < last; r++) {
    const inRow = Math.min(n, count - r * n);
    for (let c = 0; c < inRow; c++) {
      out.push({
        top: r * pitch,
        left: c * (tileWidth + TILE_GAP),
        width: tileWidth,
        height: rowHeight,
      });
    }
  }
  return out;
}

/** A loaded month: its justified boxes, one per photo in order, and the rows' height. */
export function layoutPhotos(
  aspects: readonly number[],
  width: number,
  rowHeight: number,
): { height: number; boxes: Box[] } {
  if (aspects.length === 0) return { height: 0, boxes: [] };
  const result = justifiedLayout(aspects, {
    containerWidth: width,
    containerPadding: 0,
    boxSpacing: TILE_GAP,
    targetRowHeight: rowHeight,
  });
  return {
    height: result.containerHeight,
    boxes: result.boxes.map(({ top, left, width: w, height }) => ({
      top,
      left,
      width: w,
      height,
    })),
  };
}

/** A month's full height: heading, rows and the space under it, in whole pixels, so every
 *  month starts on a pixel the browser can scroll to exactly. */
export function sectionHeight(bodyHeight: number): number {
  return SECTION_HEADER + Math.ceil(bodyHeight) + SECTION_GAP;
}

/** Where each month starts, plus the end of the last one (`n + 1` numbers). */
export function offsetsOf(heights: readonly number[]): number[] {
  const out = [0];
  for (const h of heights) out.push(out[out.length - 1]! + h);
  return out;
}

/** The month that holds the point `y`: the last one starting at or before it. */
export function indexAt(offsets: readonly number[], y: number): number {
  let lo = 0;
  let hi = offsets.length - 2;
  if (hi < 0) return -1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (offsets[mid]! <= y) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

/** The boxes (sorted by `top`, as the layout returns them) that meet `[top, bottom)`: `[start,
 *  end)` indexes. */
export function boxRange(
  boxes: readonly Box[],
  top: number,
  bottom: number,
): [number, number] {
  let lo = 0;
  let hi = boxes.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (boxes[mid]!.top + boxes[mid]!.height <= top) lo = mid + 1;
    else hi = mid;
  }
  let end = lo;
  while (end < boxes.length && boxes[end]!.top < bottom) end++;
  return [lo, end];
}

/**
 * How far to move the scroll so the month at the top of the screen stays where it is, after the
 * months above it changed height (a month loaded and replaced its estimate). A change inside that
 * month, or below it, moves nothing. 0 when the list of months itself changed. Month starts are
 * fractional and the browser keeps whole pixels, so a scroll within a pixel above a month's start
 * counts as that month.
 */
export function anchorShift(
  prev: readonly number[],
  next: readonly number[],
  scrollTop: number,
): number {
  if (prev.length !== next.length || prev.length < 2) return 0;
  const anchor = indexAt(prev, scrollTop + 1);
  return next[anchor]! - prev[anchor]!;
}

/**
 * The scroll position that brings a photo's tile back: `monthTop` is where its month starts,
 * `box` its tile in the month's body. With `offset` the tile's top lands that far below the top
 * of the screen (where it was when it was opened); without, the tile sits in the middle of the
 * screen. Never past either end of the page.
 */
export function anchorScrollTop(
  monthTop: number,
  box: Box,
  viewport: number,
  pageHeight: number,
  offset: number | null,
): number {
  const tileTop = monthTop + SECTION_HEADER + box.top;
  const wanted =
    offset === null ? tileTop - (viewport - box.height) / 2 : tileTop - offset;
  return Math.round(Math.min(Math.max(0, wanted), Math.max(0, pageHeight - viewport)));
}

/**
 * `layoutPhotos` remembered per month, so a month is laid out again only when the grid width, the
 * row height (the person's tile size) or its photos (the same array) change. Not reactive on
 * purpose: the grid calls it inside its own derived values.
 */
export function createLayoutCache(): (
  key: string,
  photos: readonly { aspect: number }[],
  width: number,
  rowHeight: number,
) => { height: number; boxes: Box[] } {
  const cache = new Map<
    string,
    {
      photos: readonly { aspect: number }[];
      width: number;
      rowHeight: number;
      geo: { height: number; boxes: Box[] };
    }
  >();
  return (key, photos, width, rowHeight) => {
    const hit = cache.get(key);
    if (
      hit &&
      hit.width === width &&
      hit.rowHeight === rowHeight &&
      hit.photos === photos
    ) {
      return hit.geo;
    }
    const geo = layoutPhotos(
      photos.map((p) => p.aspect),
      width,
      rowHeight,
    );
    cache.set(key, { photos, width, rowHeight, geo });
    return geo;
  };
}

/** The placeholder tile of photo `index` of an unloaded month of `count` photos (body
 *  coordinates): where `estimateBoxes` puts it. */
export function estimateBox(
  count: number,
  width: number,
  rowHeight: number,
  index: number,
): Box {
  const n = perRow(width, rowHeight);
  const tileWidth = (width - (n - 1) * TILE_GAP) / n;
  const row = Math.floor(Math.min(index, Math.max(0, count - 1)) / n);
  return {
    top: row * (rowHeight + TILE_GAP),
    left: (index % n) * (tileWidth + TILE_GAP),
    width: tileWidth,
    height: rowHeight,
  };
}
