import { describe, expect, it } from 'vitest';
import { moveCrop, photoAspectOf, roundCrop, zoomCrop } from './cropMath';

const pixelAspect = (crop: readonly number[], photoAspect: number): number =>
  ((crop[2]! - crop[0]!) * photoAspect) / (crop[3]! - crop[1]!);

describe('crop geometry', () => {
  it("reads the photo's shape from a served crop and the slot it fills", () => {
    // A 3:2 photo cropped to a 1:1 box: the crop is 2/3 of the width and all of the height.
    expect(photoAspectOf([0, 0, 2 / 3, 1], 1)).toBeCloseTo(1.5);
    // A crop of the whole photo in a box of the photo's own shape.
    expect(photoAspectOf([0, 0, 1, 1], 0.75)).toBeCloseTo(0.75);
  });

  it("moves the crop by a fraction of the photo and stops at the photo's edge", () => {
    const moved = moveCrop([0.1, 0, 0.6, 1], 0.2, 0.3);
    [0.3, 0, 0.8, 1].forEach((v, i) => expect(moved[i]).toBeCloseTo(v));
    expect(moveCrop([0.1, 0.1, 0.6, 0.6], -0.5, 0)).toEqual([0, 0.1, 0.5, 0.6]);
    const far = moveCrop([0.5, 0.2, 0.9, 0.6], 0.9, 0.9);
    expect(far[2]).toBeCloseTo(1);
    expect(far[3]).toBeCloseTo(1);
    expect(far[2]! - far[0]!).toBeCloseTo(0.4);
  });

  it("zooms about the crop's centre without changing its shape in pixels", () => {
    const photoAspect = 1.5;
    const crop = [0.2, 0.1, 0.8, 0.9] as const;
    const aspect = pixelAspect(crop, photoAspect);
    const closer = zoomCrop(crop, 1.25);
    expect(closer[2]! - closer[0]!).toBeCloseTo(0.6 / 1.25);
    expect((closer[0]! + closer[2]!) / 2).toBeCloseTo(0.5);
    expect(pixelAspect(closer, photoAspect)).toBeCloseTo(aspect);
    const wider = zoomCrop(closer, 1 / 1.25);
    wider.forEach((v, i) => expect(v).toBeCloseTo(crop[i]!));
  });

  it('cannot zoom out past the whole photo, and slides back inside it', () => {
    const out = zoomCrop([0.05, 0, 0.65, 1], 0.5);
    expect(out[0]).toBeGreaterThanOrEqual(0);
    expect(out[2]).toBeLessThanOrEqual(1);
    expect(out[1]).toBeGreaterThanOrEqual(0);
    expect(out[3]).toBeLessThanOrEqual(1);
  });

  it('stops zooming in before the crop is a speck', () => {
    const crop = [0.4, 0.4, 0.42, 0.42] as const;
    expect(zoomCrop(crop, 2)).toEqual([...crop]);
  });

  it("rounds to a few decimals so the sent shape stays within the server's tolerance", () => {
    expect(roundCrop([0.123456789, 0.2, 0.7, 0.9999999])).toEqual([0.12346, 0.2, 0.7, 1]);
  });
});
