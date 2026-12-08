import { describe, expect, it } from 'vitest';
import {
  SECTION_GAP,
  SECTION_HEADER,
  TILE_GAP,
  anchorScrollTop,
  anchorShift,
  boxRange,
  createLayoutCache,
  estimateBox,
  estimateBodyHeight,
  estimateBoxes,
  indexAt,
  layoutPhotos,
  offsetsOf,
  rowHeightFor,
  sectionHeight,
} from '$lib/library/timelineLayout';

describe('a month before its photos load', () => {
  it('takes the height of its rows from the served count alone', () => {
    // 1000 px rows of 200 px hold three 3:2 tiles: 7 photos make 3 rows.
    expect(estimateBodyHeight(7, 1000, 200)).toBe(3 * 200 + 2 * TILE_GAP);
    expect(estimateBodyHeight(0, 1000, 200)).toBe(0);
  });

  it('shows two photos side by side at 430 px', () => {
    const boxes = estimateBoxes(10, 414, rowHeightFor(414), 0, 1);
    expect(boxes).toHaveLength(2);
  });

  it('draws placeholders only for the rows that meet the range', () => {
    const pitch = 200 + TILE_GAP;
    const boxes = estimateBoxes(30, 1000, 200, pitch * 2, pitch * 4);
    expect(boxes).toHaveLength(6);
    expect(boxes[0]!.top).toBe(pitch * 2);
  });
});

describe('a loaded month', () => {
  it('lays its photos out in justified rows, one box per photo, in order', () => {
    const { height, boxes } = layoutPhotos([1.5, 1.5, 0.75, 1.5, 1], 1000, 200);
    expect(boxes).toHaveLength(5);
    expect(height).toBeGreaterThan(0);
    const firstRow = boxes.filter((b) => b.top === 0);
    const right = firstRow.at(-1)!;
    expect(right.left + right.width).toBeCloseTo(1000, 0);
    expect(boxes.every((b, i) => i === 0 || b.top >= boxes[i - 1]!.top)).toBe(true);
  });

  it('is empty for no photos', () => {
    expect(layoutPhotos([], 1000, 200)).toEqual({ height: 0, boxes: [] });
  });
});

describe('where months start and what meets the screen', () => {
  const heights = [100, 300, 50].map(sectionHeight);
  const offsets = offsetsOf(heights);

  it('adds the heading and the space under each month, in whole pixels', () => {
    expect(heights[0]).toBe(SECTION_HEADER + 100 + SECTION_GAP);
    expect(sectionHeight(100.2)).toBe(SECTION_HEADER + 101 + SECTION_GAP);
    expect(offsets).toEqual([0, heights[0], heights[0]! + heights[1]!, offsets[3]]);
  });

  it('finds the month that holds a point', () => {
    expect(indexAt(offsets, 0)).toBe(0);
    expect(indexAt(offsets, offsets[1]! - 1)).toBe(0);
    expect(indexAt(offsets, offsets[1]!)).toBe(1);
    expect(indexAt(offsets, 1e9)).toBe(2);
    expect(indexAt([0], 10)).toBe(-1);
  });

  it('finds the boxes that meet a range', () => {
    const boxes = [0, 0, 104, 104, 208].map((top) => ({
      top,
      left: 0,
      width: 10,
      height: 100,
    }));
    expect(boxRange(boxes, 0, 50)).toEqual([0, 2]);
    expect(boxRange(boxes, 150, 210)).toEqual([2, 5]);
    expect(boxRange(boxes, 400, 500)).toEqual([5, 5]);
  });
});

describe('keeping the screen still when a month above it loads', () => {
  const prev = offsetsOf([500, 500, 500, 500]);

  it('moves the scroll by the change of the months above the top of the screen', () => {
    const next = offsetsOf([500, 620, 500, 500]);
    expect(anchorShift(prev, next, 1200)).toBe(120);
  });

  it('moves nothing for a change in the month at the top or below it', () => {
    expect(anchorShift(prev, offsetsOf([500, 620, 500, 500]), 700)).toBe(0);
    expect(anchorShift(prev, offsetsOf([500, 500, 380, 500]), 700)).toBe(0);
  });

  it('takes a scroll a fraction of a pixel above a month as that month', () => {
    const before = offsetsOf([500.4, 500, 500, 500]);
    const after = offsetsOf([620.4, 500, 500, 500]);
    expect(anchorShift(before, after, 500)).toBe(120);
  });

  it('moves nothing when the list of months itself changed', () => {
    expect(anchorShift(prev, offsetsOf([500, 500]), 1200)).toBe(0);
  });
});

describe('where the scroll goes to bring a photo back', () => {
  const box = { top: 400, left: 0, width: 300, height: 200 };
  // the month starts at 5000: the tile's top is 5000 + heading + 400
  const tileTop = 5000 + SECTION_HEADER + 400;

  it('puts the tile where it stood when it was opened', () => {
    expect(anchorScrollTop(5000, box, 900, 20000, 130)).toBe(tileTop - 130);
  });

  it('puts a tile with no remembered place in the middle of the screen', () => {
    expect(anchorScrollTop(5000, box, 900, 20000, null)).toBe(tileTop - 350);
  });

  it('stays inside the page at both ends', () => {
    expect(anchorScrollTop(0, { ...box, top: 0 }, 900, 20000, 500)).toBe(0);
    expect(anchorScrollTop(19800, box, 900, 20000, 0)).toBe(19100);
  });
});

describe('the layout cache', () => {
  it('lays a month out again only for new photos, a new width or a new tile size', () => {
    const layout = createLayoutCache();
    const photos = [{ aspect: 1.5 }, { aspect: 1 }];
    const first = layout('2024-05', photos, 1000, 200);
    expect(layout('2024-05', photos, 1000, 200)).toBe(first);
    expect(layout('2024-05', photos, 800, 200)).not.toBe(first);
    expect(layout('2024-05', [...photos], 800, 200)).not.toBe(first);
    expect(layout('2024-05', photos, 1000, 380)).not.toBe(first);
  });
});

describe('estimateBox', () => {
  it('is the tile estimateBoxes places for that photo', () => {
    const all = estimateBoxes(37, 1000, 200, 0, 1e9);
    for (const i of [0, 1, 5, 6, 36]) {
      expect(estimateBox(37, 1000, 200, i)).toEqual(all[i]);
    }
  });
});
