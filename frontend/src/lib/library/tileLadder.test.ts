import { describe, expect, it } from 'vitest';
import library from '$contracts/openapi/library_models.json';
import {
  DEFAULT_RUNG,
  RUNG_COUNT,
  RUNG_SCALE,
  CROP_SIDES,
  RUNG_WORDS,
  cropSide,
  TILE_FAMILIES,
  clampRung,
  scaledPx,
} from './tileLadder';

interface RungSchema {
  properties: Record<string, { exclusiveMaximum: number; minimum: number }>;
}
const rungs = (
  library as unknown as { components: { schemas: Record<string, RungSchema> } }
).components.schemas.TileSizeRungs!;

describe('the tile ladder', () => {
  it('has the families and the number of rungs the wire has', () => {
    expect(Object.keys(rungs.properties).sort()).toEqual([...TILE_FAMILIES].sort());
    expect(RUNG_COUNT).toBe(rungs.properties.timeline.exclusiveMaximum);
    expect(RUNG_WORDS).toHaveLength(RUNG_COUNT);
    expect(rungs.properties.timeline.minimum).toBe(0);
  });

  it('puts the default rung at exactly the size a screen drew before the control', () => {
    expect(RUNG_SCALE[DEFAULT_RUNG]).toBe(1);
    expect(scaledPx(200, DEFAULT_RUNG)).toBe(200);
  });

  it('grows with the rung and stays inside the ladder', () => {
    const sizes = Array.from({ length: RUNG_COUNT }, (_, r) => scaledPx(200, r));
    expect([...sizes].sort((a, b) => a - b)).toEqual(sizes);
    expect(new Set(sizes).size).toBe(RUNG_COUNT);
    expect(clampRung(-3)).toBe(0);
    expect(clampRung(99)).toBe(RUNG_COUNT - 1);
    expect(scaledPx(200, 99)).toBe(scaledPx(200, RUNG_COUNT - 1));
  });

  it('asks the engine for one of five crop sizes, never a size in between', () => {
    expect(CROP_SIDES).toHaveLength(RUNG_COUNT);
    expect(cropSide(DEFAULT_RUNG)).toBe(160);
    expect([...CROP_SIDES].sort((a, b) => a - b)).toEqual([...CROP_SIDES]);
    expect(cropSide(-1)).toBe(CROP_SIDES[0]);
    expect(cropSide(99)).toBe(CROP_SIDES[RUNG_COUNT - 1]);
  });
});
