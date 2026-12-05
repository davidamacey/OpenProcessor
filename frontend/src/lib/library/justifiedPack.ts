/**
 * The justified rows of a photo list (`layoutPhotos`, the timeline's own layout) cut into the rows
 * a virtual list mounts: each row knows its height and where each photo stands inside it.
 */
import type { Pack, PackedRow } from '$lib/virtual/pack';
import { layoutPhotos, rowHeightFor, type Box } from './timelineLayout';

export function justifiedPack<T>(aspectOf: (item: T) => number): Pack<T> {
  return (items, width) => {
    const { boxes } = layoutPhotos(items.map(aspectOf), width, rowHeightFor(width));
    const rows: PackedRow[] = [];
    let start = 0;
    for (let i = 1; i <= boxes.length; i++) {
      if (i < boxes.length && boxes[i]!.top === boxes[start]!.top) continue;
      const top = boxes[start]!.top;
      const inRow: Box[] = boxes.slice(start, i).map((b) => ({ ...b, top: b.top - top }));
      rows.push({ start, end: i, height: boxes[start]!.height, boxes: inRow });
      start = i;
    }
    return rows;
  };
}
