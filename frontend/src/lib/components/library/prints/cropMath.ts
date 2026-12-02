/**
 * Moving and zooming a crop. A crop is a rectangle of the oriented photo as fractions; the
 * server only accepts one whose shape in pixels equals the slot's, so everything here keeps that
 * shape: a move keeps the size, a zoom scales both sides by the same factor. The shape itself and
 * whether the result is allowed (a cut face, a length) are the server's.
 */
export type Crop = [number, number, number, number];

/** The smallest side of a crop, as a fraction of the photo. */
const MIN_SIDE = 0.05;

/** The photo's width over its height, from a served crop and the shape of the slot it fills. */
export function photoAspectOf(crop: readonly number[], slotAspect: number): number {
  return (slotAspect * (crop[3]! - crop[1]!)) / (crop[2]! - crop[0]!);
}

const clamp = (v: number, lo: number, hi: number): number =>
  Math.min(hi, Math.max(lo, v));

/** The crop moved by `dx` and `dy` (fractions of the photo), kept inside the photo. */
export function moveCrop(crop: readonly number[], dx: number, dy: number): Crop {
  const w = crop[2]! - crop[0]!;
  const h = crop[3]! - crop[1]!;
  const x0 = clamp(crop[0]! + dx, 0, 1 - w);
  const y0 = clamp(crop[1]! + dy, 0, 1 - h);
  return [x0, y0, x0 + w, y0 + h];
}

/** The crop `factor` times closer (above 1) or wider (below 1) about its centre, in the same
 *  shape, never past the whole photo and never smaller than a few percent of it. */
export function zoomCrop(crop: readonly number[], factor: number): Crop {
  const w = (crop[2]! - crop[0]!) / factor;
  const h = (crop[3]! - crop[1]!) / factor;
  if (w < MIN_SIDE || h < MIN_SIDE) return [...crop] as Crop;
  const fit = Math.min(1, 1 / w, 1 / h);
  const nw = w * fit;
  const nh = h * fit;
  const cx = (crop[0]! + crop[2]!) / 2;
  const cy = (crop[1]! + crop[3]!) / 2;
  const x0 = clamp(cx - nw / 2, 0, 1 - nw);
  const y0 = clamp(cy - nh / 2, 0, 1 - nh);
  return [x0, y0, x0 + nw, y0 + nh];
}

/** The crop rounded to five decimals, as it is sent. */
export function roundCrop(crop: readonly number[]): Crop {
  return crop.map((v) => Math.round(v * 1e5) / 1e5) as Crop;
}
