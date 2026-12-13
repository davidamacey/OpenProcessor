import { describe, expect, it } from 'vitest';
import { cellRect, parseRgb, rampColour, regionRect } from '$lib/library/focusOverlay';

describe('cellRect', () => {
  it('tiles the rectangle with no gap or overlap', () => {
    const cols = 3;
    const rows = 2;
    let area = 0;
    for (let i = 0; i < cols * rows; i += 1) {
      const c = cellRect(i, cols, rows, 100, 50);
      area += c.width * c.height;
    }
    expect(area).toBe(100 * 50);
  });

  it('places a cell row by row from the top left', () => {
    expect(cellRect(0, 4, 2, 200, 100)).toEqual({ x: 0, y: 0, width: 50, height: 50 });
    expect(cellRect(5, 4, 2, 200, 100)).toEqual({ x: 50, y: 50, width: 50, height: 50 });
  });
});

describe('regionRect', () => {
  it('scales a normalized box to the rectangle', () => {
    expect(regionRect([0.25, 0.5, 0.75, 1], 400, 200)).toEqual({
      x: 100,
      y: 100,
      width: 200,
      height: 100,
    });
  });

  it('clamps a box that leaves the photo', () => {
    expect(regionRect([-0.2, 0, 1.4, 1], 100, 100)).toEqual({
      x: 0,
      y: 0,
      width: 100,
      height: 100,
    });
  });
});

describe('colour', () => {
  const soft = { r: 255, g: 0, b: 0 };
  const sharp = { r: 0, g: 255, b: 0 };

  it('runs from the soft token at 0 to the sharp token at 255', () => {
    expect(rampColour(0, soft, sharp)).toEqual(soft);
    expect(rampColour(255, soft, sharp)).toEqual(sharp);
    expect(rampColour(300, soft, sharp)).toEqual(sharp);
  });

  it('reads a computed token in both rgb notations and refuses other text', () => {
    expect(parseRgb('rgb(48 209 88)')).toEqual({ r: 48, g: 209, b: 88 });
    expect(parseRgb('rgb(48, 209, 88)')).toEqual({ r: 48, g: 209, b: 88 });
    expect(parseRgb('')).toBeNull();
    expect(parseRgb('#fff')).toBeNull();
  });
});
