import { describe, expect, it } from 'vitest';
import type { PrintPage } from '$contracts/ts/libraryWire';
import { boxPx, fontPx, fillImagePx, scaleOf, spreadsOf } from './pageGeometry';

const page = (id: string, side: string): PrintPage =>
  ({ page_id: id, side }) as PrintPage;

describe('page geometry from the served millimetres', () => {
  it('scales the trim box to the view width, whatever the width', () => {
    expect(scaleOf(420, [210, 297])).toBe(2);
    expect(scaleOf(210, [210, 297])).toBe(1);
  });

  it('places a box at its served millimetres, and lets a box that grows into the bleed leave the page', () => {
    expect(boxPx([10, 20, 200, 150], 2)).toEqual({
      left: 20,
      top: 40,
      width: 380,
      height: 260,
    });
    expect(boxPx([10, 20, 200, 150], 1)).toEqual({
      left: 10,
      top: 20,
      width: 190,
      height: 130,
    });
    expect(boxPx([-3, -3, 213, 150], 1)).toEqual({
      left: -3,
      top: -3,
      width: 216,
      height: 153,
    });
  });

  it('turns a served point size into pixels at the view scale', () => {
    expect(fontPx(72, 1)).toBeCloseTo(25.4);
    expect(fontPx(10, 2)).toBeCloseTo(7.0556, 3);
  });

  it('positions the whole photo so that exactly the served crop fills the box', () => {
    // A 100 x 50 mm box at scale 2 shows the middle half of the photo's width.
    expect(fillImagePx([0, 0, 100, 50], [0.25, 0, 0.75, 1], 2)).toEqual({
      left: -100,
      top: 0,
      width: 400,
      height: 100,
    });
    expect(fillImagePx([0, 0, 100, 50], [0, 0.5, 1, 1], 1)).toEqual({
      left: 0,
      top: -50,
      width: 100,
      height: 100,
    });
  });

  it('groups pages into spreads by the served side: a left page with the right page after it, anything else alone', () => {
    const pages = [
      page('c', 'single'),
      page('a', 'left'),
      page('b', 'right'),
      page('d', 'right'),
      page('e', 'left'),
      page('f', 'single'),
    ];
    expect(spreadsOf(pages).map((s) => s.map((p) => p.page_id))).toEqual([
      ['c'],
      ['a', 'b'],
      ['d'],
      ['e'],
      ['f'],
    ]);
  });
});
