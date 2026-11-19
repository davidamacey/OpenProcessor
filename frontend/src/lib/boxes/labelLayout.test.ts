import { describe, expect, it } from 'vitest';
import { stackOffsets, type LabelRect } from './labelLayout';

const rect = (left: number, top: number, width = 50, height = 14): LabelRect => ({
  left,
  top,
  width,
  height,
});

describe('stackOffsets', () => {
  it('leaves labels that do not touch where they are', () => {
    expect(stackOffsets([rect(0, 100), rect(60, 100), rect(0, 130)])).toEqual([0, 0, 0]);
  });

  it('lifts the later of two labels that overlap, by one row, in the order given', () => {
    const [first, second] = stackOffsets([rect(0, 100), rect(30, 100)]);
    expect(first).toBe(0);
    expect(second).toBeGreaterThanOrEqual(14);
  });

  it('keeps stacking so no two labels end up overlapping', () => {
    const rects = [rect(0, 100), rect(10, 100), rect(20, 100), rect(30, 102)];
    const offsets = stackOffsets(rects);
    const placed = rects.map((r, i) => ({ ...r, top: r.top - offsets[i] }));
    for (let i = 0; i < placed.length; i++)
      for (let j = i + 1; j < placed.length; j++) {
        const a = placed[i];
        const b = placed[j];
        const apart =
          a.left + a.width <= b.left ||
          b.left + b.width <= a.left ||
          a.top + a.height <= b.top ||
          b.top + b.height <= a.top;
        expect(apart).toBe(true);
      }
  });

  it('is empty for no labels', () => {
    expect(stackOffsets([])).toEqual([]);
  });

  it('reads the fields of a DOMRect, whose getters a spread would lose', () => {
    const dom = (left: number, top: number) => new DOMRect(left, top, 50, 14);
    const [first, second] = stackOffsets([dom(0, 100), dom(30, 100)]);
    expect(first).toBe(0);
    expect(second).toBeGreaterThanOrEqual(14);
  });
});
