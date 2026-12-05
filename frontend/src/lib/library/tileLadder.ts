/**
 * The ladder of tile sizes, as pure numbers. A person chooses a rung (0 smallest to 4 largest) for
 * each family of grids; every screen turns the rung into pixels from its own base size (the row
 * height of a justified grid, the narrowest column of an equal-column grid), so the middle rung is
 * exactly what the screen drew before the control existed.
 *
 * The number of rungs is the wire's (`TileSizes` carries 0 to 4); `tileLadder.test.ts` reads it
 * from the generated schema.
 */

/** The families of grids that keep their own rung, as the wire names them. */
export const TILE_FAMILIES = [
  'timeline',
  'search',
  'collections',
  'people',
  'duplicates',
  'workspace',
] as const;
export type TileFamily = (typeof TILE_FAMILIES)[number];

/** How much each rung scales a screen's base size. */
export const RUNG_SCALE = [0.6, 0.8, 1, 1.4, 1.9] as const;
export const RUNG_COUNT = RUNG_SCALE.length;
export const DEFAULT_RUNG = 2;

/** The words a screen reader says for each rung. */
export const RUNG_WORDS = ['Smallest', 'Small', 'Medium', 'Large', 'Largest'] as const;

export function clampRung(rung: number): number {
  return Math.min(RUNG_COUNT - 1, Math.max(0, Math.round(rung)));
}

/** `base` pixels at the rung. */
export function scaledPx(base: number, rung: number): number {
  return Math.round(base * RUNG_SCALE[clampRung(rung)]!);
}

/** The long side of the crop thumbnail a workspace card asks for at each rung. A crop is cut by the
 *  engine once for each size asked, so the sizes are these five, never a continuous range. */
export const CROP_SIDES = [96, 128, 160, 256, 384] as const;

export function cropSide(rung: number): number {
  return CROP_SIDES[clampRung(rung)]!;
}
