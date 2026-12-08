/**
 * Where a grid takes the person back to when the photo viewer closes: the photo, not a pixel
 * offset, because the timeline is laid out from month counts and its heights change as months
 * load. The grid records the photo it opened (its month and where its tile stood on screen); the
 * viewer records the photo it is showing as the person steps on; the grid, mounted again by Back
 * or by the viewer's close button, takes the record and scrolls to that photo.
 *
 * SvelteKit's `snapshot` (https://svelte.dev/docs/kit/snapshots) is captured when the grid is
 * left, so it would hold the photo that was opened and miss the ones stepped to in the viewer;
 * this record is updated by the viewer and so follows them. Like a snapshot it lives in
 * `sessionStorage`: per tab, view state only, and a reload of the viewer keeps it. Anything
 * unreadable is no anchor: the grid then opens at the top.
 */
const KEY = 'cropwright.gridAnchor';

export interface OpenedPhoto {
  /** The list the photo was opened from (its address), so another list never takes the record. */
  listKey: string;
  imageId: string;
  /** The month the tile was in. */
  month: string;
  /** How far below the top of the grid's scroller the tile's top was. */
  offset: number;
}

/** What the grid scrolls to. `month` and `offset` are null for a photo stepped to in the viewer:
 *  the server says its month, and it is brought to the middle of the screen. */
export interface GridAnchor {
  imageId: string;
  month: string | null;
  offset: number | null;
}

interface Remembered {
  opened: OpenedPhoto;
  /** The photo the viewer shows now. */
  viewing: string;
}

function isRemembered(v: unknown): v is Remembered {
  if (typeof v !== 'object' || v === null) return false;
  const { opened, viewing } = v as Partial<Remembered>;
  return (
    typeof viewing === 'string' &&
    typeof opened === 'object' &&
    opened !== null &&
    typeof opened.listKey === 'string' &&
    typeof opened.imageId === 'string' &&
    typeof opened.month === 'string' &&
    typeof opened.offset === 'number'
  );
}

function read(): Remembered | null {
  try {
    const raw = sessionStorage.getItem(KEY);
    const parsed: unknown = raw === null ? null : JSON.parse(raw);
    return isRemembered(parsed) ? parsed : null;
  } catch {
    return null;
  }
}

function write(record: Remembered | null): void {
  try {
    if (record) sessionStorage.setItem(KEY, JSON.stringify(record));
    else sessionStorage.removeItem(KEY);
  } catch {
    // Storage that cannot be written leaves the grid opening at the top.
  }
}

/**
 * The scroll position that brings a tile of a plain scrolling list back (the search results; the
 * month grids have their own, `anchorScrollTop`). `scroller` is where it is scrolled to and where
 * it sits on the screen, `tile` where the tile sits on the screen now. With `offset` the tile's
 * top lands that far below the top of the scroller (where it was when it was opened); without,
 * the tile is in the middle. Never above the top.
 */
export function scrollTopForTile(
  scroller: { scrollTop: number; top: number; height: number },
  tile: { top: number; height: number },
  offset: number | null,
): number {
  const now = tile.top - scroller.top;
  const wanted = offset === null ? (scroller.height - tile.height) / 2 : offset;
  return Math.max(0, Math.round(scroller.scrollTop + now - wanted));
}

/** The grid opens a photo in the viewer. */
export function rememberOpened(opened: OpenedPhoto): void {
  write({ opened, viewing: opened.imageId });
}

/** The viewer shows this photo now (it opened, or the person stepped to it). */
export function rememberViewing(imageId: string): void {
  const record = read();
  if (record && record.viewing !== imageId) write({ ...record, viewing: imageId });
}

/** The anchor for the grid of `listKey`, once: the record is gone after it is taken, and a
 *  record of another list is dropped, so a later visit never scrolls to a stale photo. */
export function takeAnchor(listKey: string): GridAnchor | null {
  const record = read();
  write(null);
  if (!record || record.opened.listKey !== listKey) return null;
  const { opened, viewing } = record;
  return viewing === opened.imageId
    ? { imageId: viewing, month: opened.month, offset: opened.offset }
    : { imageId: viewing, month: null, offset: null };
}
