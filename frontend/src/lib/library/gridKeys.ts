/**
 * Where a key moves the focus in the photo grid: left and right walk the served order, up and
 * down go to the nearest photo of the row above or below (by the tiles on screen, since rows
 * are justified and do not line up in columns).
 */

export interface TileRect {
  id: string;
  top: number;
  left: number;
  width: number;
  height: number;
}

/** The id `step` places from `id` in the served order; null at either end or for an unknown
 *  id. */
export function neighbourId(
  ids: readonly string[],
  id: string,
  step: 1 | -1,
): string | null {
  const at = ids.indexOf(id);
  if (at < 0) return null;
  return ids[at + step] ?? null;
}

/** The tile of the nearest row above (`up`) or below, closest to `from` across. */
export function nearestInRow(
  from: TileRect,
  tiles: readonly TileRect[],
  dir: 'up' | 'down',
): string | null {
  const centre = (t: TileRect) => t.left + t.width / 2;
  const beyond = tiles.filter((t) =>
    dir === 'down' ? t.top >= from.top + from.height : t.top + t.height <= from.top,
  );
  if (beyond.length === 0) return null;
  const rowTop =
    dir === 'down'
      ? Math.min(...beyond.map((t) => t.top))
      : Math.max(...beyond.map((t) => t.top));
  const row = beyond.filter((t) => Math.abs(t.top - rowTop) < 1);
  const x = centre(from);
  row.sort((a, b) => Math.abs(centre(a) - x) - Math.abs(centre(b) - x));
  return row[0]!.id;
}
