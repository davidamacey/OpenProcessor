import { describe, expect, it } from 'vitest';
import {
  EDITOR_LEVELS,
  FIT,
  MAX_DEVICE_ZOOM,
  clampViewport,
  fitScale,
  focusViewport,
  followed,
  maxScale,
  nextTarget,
  osdZoom,
  percentOfTrueSize,
  photoRect,
  scaleOf,
  scaleOfOsdZoom,
  toViewport,
  trueScale,
  trueSizeAt,
  zoomedBy,
} from '$lib/library/zoomPan';

const PHOTO = { width: 4000, height: 3000 };
const STAGE = { width: 1000, height: 800 };

describe('the levels', () => {
  it('are the editor whole-frame cuts', () => {
    expect(EDITOR_LEVELS).toEqual([1280, 2560, 4096, 8192]);
  });
});

describe('fit and true size', () => {
  it('fits the photo along its tighter side', () => {
    expect(fitScale(PHOTO, STAGE)).toBeCloseTo(0.25);
    expect(fitScale({ width: 1000, height: 4000 }, STAGE)).toBeCloseTo(0.2);
  });

  it('puts one photo pixel on one device pixel at true size, at pixel ratio 1 and 2', () => {
    expect(trueScale(1)).toBe(1);
    expect(trueScale(2)).toBe(0.5);
    expect(percentOfTrueSize(trueScale(1), 1)).toBe(100);
    expect(percentOfTrueSize(trueScale(2), 2)).toBe(100);
  });

  it('reads an absent pixel ratio as 1', () => {
    expect(trueScale(0)).toBe(1);
    expect(trueScale(Number.NaN)).toBe(1);
  });

  it('names the fitted photo by its share of true size', () => {
    expect(percentOfTrueSize(0.25, 1)).toBe(25);
    expect(percentOfTrueSize(0.25, 2)).toBe(50);
  });

  it('allows four device pixels per photo pixel, and never less than fit', () => {
    expect(maxScale(PHOTO, STAGE, 1)).toBe(MAX_DEVICE_ZOOM);
    expect(maxScale(PHOTO, STAGE, 2)).toBe(MAX_DEVICE_ZOOM / 2);
    expect(maxScale({ width: 10, height: 10 }, { width: 1000, height: 1000 }, 1)).toBe(
      100,
    );
  });
});

describe('OpenSeadragon zoom', () => {
  it('turns a scale into the zoom of the viewer and back', () => {
    const z = osdZoom(0.25, PHOTO, STAGE);
    expect(z).toBeCloseTo(1);
    expect(scaleOfOsdZoom(z, PHOTO, STAGE)).toBeCloseTo(0.25);
    expect(scaleOfOsdZoom(osdZoom(1, PHOTO, STAGE), PHOTO, STAGE)).toBeCloseTo(1);
  });
});

describe('viewports', () => {
  it('relates the zoom to fit', () => {
    expect(toViewport(0.5, 0.5, 0.5, PHOTO, STAGE).rel).toBeCloseTo(2);
    expect(scaleOf({ cx: 0.5, cy: 0.5, rel: 2 }, PHOTO, STAGE)).toBeCloseTo(0.5);
  });

  it('does not zoom out past fit', () => {
    expect(clampViewport({ cx: 0.3, cy: 0.9, rel: 0.2 }, PHOTO, STAGE, 1)).toEqual(FIT);
  });

  it('does not zoom in past four device pixels per photo pixel', () => {
    const got = clampViewport({ cx: 0.5, cy: 0.5, rel: 1000 }, PHOTO, STAGE, 2);
    expect(scaleOf(got, PHOTO, STAGE)).toBeCloseTo(MAX_DEVICE_ZOOM / 2);
  });

  it('keeps the photo covering the pane when zoomed in', () => {
    const vp = clampViewport({ cx: 0, cy: 1, rel: 4 }, PHOTO, STAGE, 1);
    const rect = photoRect(vp, PHOTO, STAGE);
    expect(rect.left).toBeCloseTo(0);
    expect(rect.top + rect.height).toBeCloseTo(STAGE.height);
  });

  it('centers the photo on an axis where it is smaller than the pane', () => {
    const wide = { width: 4000, height: 500 };
    const vp = clampViewport({ cx: 0.5, cy: 0.9, rel: 1.5 }, wide, STAGE, 1);
    expect(vp.cy).toBe(0.5);
  });

  it('zooms about the center by a factor, clamped', () => {
    expect(zoomedBy(FIT, 2, PHOTO, STAGE, 1).rel).toBe(2);
    expect(zoomedBy(FIT, 0.5, PHOTO, STAGE, 1)).toEqual(FIT);
  });
});

describe('true size on a target', () => {
  it('centers true size on the middle of a box at pixel ratio 1', () => {
    const vp = focusViewport([0.4, 0.4, 0.6, 0.5], PHOTO, STAGE, 1);
    expect(vp.cx).toBeCloseTo(0.5);
    expect(vp.cy).toBeCloseTo(0.45);
    expect(scaleOf(vp, PHOTO, STAGE)).toBeCloseTo(1);
  });

  it('is half as large on screen at pixel ratio 2 (one photo pixel per device pixel)', () => {
    const vp = focusViewport([0.4, 0.4, 0.6, 0.5], PHOTO, STAGE, 2);
    expect(scaleOf(vp, PHOTO, STAGE)).toBeCloseTo(0.5);
  });

  it('is clamped when the target sits at an edge', () => {
    const vp = focusViewport([0, 0, 0.05, 0.05], PHOTO, STAGE, 1);
    const rect = photoRect(vp, PHOTO, STAGE);
    expect(rect.left).toBeCloseTo(0);
    expect(rect.top).toBeCloseTo(0);
  });

  it('centers on a given point', () => {
    const vp = trueSizeAt(0.5, 0.5, PHOTO, STAGE, 1);
    const rect = photoRect(vp, PHOTO, STAGE);
    expect(rect.left + rect.width / 2).toBeCloseTo(STAGE.width / 2);
  });
});

describe('targets', () => {
  it('step on and wrap, the first press going to the first', () => {
    expect(nextTarget(-1, 3)).toBe(0);
    expect(nextTarget(0, 3)).toBe(1);
    expect(nextTarget(2, 3)).toBe(0);
    expect(nextTarget(-1, 0)).toBe(-1);
  });
});

describe('the photo rectangle', () => {
  it('is the fitted photo, centered, at fit', () => {
    const rect = photoRect(FIT, PHOTO, STAGE);
    expect(rect.width).toBeCloseTo(1000);
    expect(rect.height).toBeCloseTo(750);
    expect(rect.left).toBeCloseTo(0);
    expect(rect.top).toBeCloseTo(25);
  });

  it('moves with the viewport so a layer in photo coordinates follows', () => {
    const vp = { cx: 0.75, cy: 0.5, rel: 2 };
    const rect = photoRect(vp, PHOTO, STAGE);
    expect(rect.left + 0.75 * rect.width).toBeCloseTo(STAGE.width / 2);
  });
});

describe('following another pane', () => {
  const moved = { cx: 0.2, cy: 0.3, rel: 3 };
  it('is the same viewport in synced mode', () => {
    expect(followed(moved, 'synced')).toEqual(moved);
  });
  it('is none in subject mode', () => {
    expect(followed(moved, 'subject')).toBeNull();
  });
});
