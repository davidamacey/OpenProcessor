import { describe, expect, it } from 'vitest';
import {
  DEFAULT_BOX,
  MIN_SIDE,
  boxFromPoints,
  moveBox,
  resizeBox,
} from '$lib/components/library/viewer/drawBox';

describe('boxFromPoints', () => {
  it('makes the box from any two corners, in any direction', () => {
    expect(boxFromPoints({ x: 0.5, y: 0.6 }, { x: 0.2, y: 0.1 })).toEqual([
      0.2, 0.1, 0.5, 0.6,
    ]);
  });

  it('keeps the box inside the photo', () => {
    expect(boxFromPoints({ x: -0.2, y: 0.1 }, { x: 1.4, y: 0.5 })).toEqual([
      0, 0.1, 1, 0.5,
    ]);
  });

  it('is nothing when a side is smaller than the least box', () => {
    expect(
      boxFromPoints({ x: 0.5, y: 0.5 }, { x: 0.5 + MIN_SIDE / 2, y: 0.9 }),
    ).toBeNull();
  });
});

describe('moveBox', () => {
  it('moves the whole box', () => {
    expect(moveBox([0.1, 0.1, 0.3, 0.3], 0.1, 0)).toEqual([0.2, 0.1, 0.4, 0.3]);
  });

  it('stops at the edge of the photo and keeps its size', () => {
    const [x1, , x2] = moveBox([0.7, 0.1, 0.95, 0.3], 0.2, 0);
    expect(x2).toBe(1);
    expect(x2 - x1).toBeCloseTo(0.25);
  });
});

describe('resizeBox', () => {
  it('grows and shrinks from the lower right corner', () => {
    expect(resizeBox([0.1, 0.1, 0.3, 0.3], 0.1, 0.1)).toEqual([0.1, 0.1, 0.4, 0.4]);
  });

  it('never makes a side smaller than the least box or leaves the photo', () => {
    const small = resizeBox([0.1, 0.1, 0.12, 0.12], -0.5, -0.5);
    expect(small[2] - small[0]).toBeCloseTo(MIN_SIDE);
    expect(resizeBox([0.1, 0.1, 0.95, 0.95], 0.5, 0.5)).toEqual([0.1, 0.1, 1, 1]);
  });
});

describe('DEFAULT_BOX', () => {
  it('is a box inside the photo', () => {
    expect(DEFAULT_BOX[0]).toBeGreaterThanOrEqual(0);
    expect(DEFAULT_BOX[2]).toBeLessThanOrEqual(1);
  });
});
