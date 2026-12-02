/**
 * Page geometry for drawing, from what the server serves: every box is in millimetres from the
 * top-left of the trim box and a crop is a rectangle of the photo as fractions. This turns them
 * into pixels at a view width; it decides no layout, no crop and no level.
 */
import type { PrintPage } from '$contracts/ts/libraryWire';

const MM_PER_POINT = 25.4 / 72;

export interface Px {
  left: number;
  top: number;
  width: number;
  height: number;
}

/** Pixels per millimetre for a page of `trim` ([width, height] in mm) drawn `widthPx` wide. */
export function scaleOf(widthPx: number, trim: readonly number[]): number {
  return widthPx / trim[0]!;
}

/** A served `[x0, y0, x1, y1]` box in millimetres, in pixels at `scale`. */
export function boxPx(box: readonly number[], scale: number): Px {
  const [x0, y0, x1, y1] = box as [number, number, number, number];
  return {
    left: x0 * scale,
    top: y0 * scale,
    width: (x1 - x0) * scale,
    height: (y1 - y0) * scale,
  };
}

/** A served point size in pixels at `scale`. */
export function fontPx(sizePt: number, scale: number): number {
  return sizePt * MM_PER_POINT * scale;
}

/** The whole photo, placed inside its slot so exactly the served `crop` is what shows. */
export function fillImagePx(
  box: readonly number[],
  crop: readonly number[],
  scale: number,
): Px {
  const slot = boxPx(box, scale);
  const [x0, y0, x1, y1] = crop as [number, number, number, number];
  const width = slot.width / (x1 - x0);
  const height = slot.height / (y1 - y0);
  return { left: 0 - x0 * width, top: 0 - y0 * height, width, height };
}

/** The pages as they lie open: a left page with the right page that follows it, anything else
 *  alone. The sides are the server's. */
export function spreadsOf(pages: readonly PrintPage[]): PrintPage[][] {
  const spreads: PrintPage[][] = [];
  for (let i = 0; i < pages.length; i += 1) {
    const page = pages[i]!;
    const next = pages[i + 1];
    if (page.side === 'left' && next?.side === 'right') {
      spreads.push([page, next]);
      i += 1;
    } else {
      spreads.push([page]);
    }
  }
  return spreads;
}
