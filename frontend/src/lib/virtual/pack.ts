/**
 * How the items of a long list are packed into the rows a virtual list draws. A row is the unit
 * the virtualiser mounts and measures, so "what is on screen" is a few rows whatever the length of
 * the list. A pack is a function of the items and the measured width, so a resize repacks.
 */
import type { Box } from '$lib/library/timelineLayout';

export interface PackedRow {
  /** The items `[start, end)` of the list that this row holds. */
  start: number;
  end: number;
  /** A row of equal columns (CSS grid). */
  columns?: number;
  /** A row whose height is known from its layout, with each item's box inside it (justified). */
  height?: number;
  boxes?: readonly Box[];
}

export type Pack<T> = (items: readonly T[], width: number) => PackedRow[];

/** One row per item: a list of full-width rows. */
export function listPack<T>(items: readonly T[]): PackedRow[] {
  return items.map((_, i) => ({ start: i, end: i + 1 }));
}

export interface GridPackOptions<T> {
  /** The narrowest a tile may be, in pixels. */
  min: number;
  /** Space between tiles, in pixels. */
  gap: number;
  /** An item that takes a whole row to itself (a heading between groups of tiles). */
  full?: (item: T) => boolean;
}

/** Tiles of at least `min` pixels in as many equal columns as the measured width holds. */
export function gridPack<T>({ min, gap, full }: GridPackOptions<T>): Pack<T> {
  return (items, width) => {
    const columns = Math.max(1, Math.floor((width + gap) / (min + gap)));
    const rows: PackedRow[] = [];
    let start = 0;
    for (let i = 0; i < items.length; i++) {
      if (full?.(items[i]!)) {
        if (i > start) rows.push({ start, end: i, columns });
        rows.push({ start: i, end: i + 1, columns: 1 });
        start = i + 1;
      } else if (i + 1 - start === columns) {
        rows.push({ start, end: i + 1, columns });
        start = i + 1;
      }
    }
    if (start < items.length) rows.push({ start, end: items.length, columns });
    return rows;
  };
}

/** The row that holds item `index`; -1 when no row does. */
export function rowOfItem(rows: readonly PackedRow[], index: number): number {
  let lo = 0;
  let hi = rows.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const row = rows[mid]!;
    if (index < row.start) hi = mid - 1;
    else if (index >= row.end) lo = mid + 1;
    else return mid;
  }
  return -1;
}
