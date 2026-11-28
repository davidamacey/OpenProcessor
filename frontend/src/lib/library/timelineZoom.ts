/**
 * The zoom level of the timeline: which bucket size the grid groups photos by (the wire's
 * `Granularity`: year, month or day). The level is in the address (`zoom`), so it can be shared
 * and Back keeps it; the month level, the server's default, is left out of it.
 */
/** From the widest to the closest: the wire's `Granularity` values. */
export const ZOOMS = ['year', 'month', 'day'] as const;
export type Zoom = (typeof ZOOMS)[number];
const KEY = 'zoom';
const DEFAULT: Zoom = 'month';

export function zoomOf(params: Pick<URLSearchParams, 'get'>): Zoom {
  const raw = params.get(KEY);
  return ZOOMS.find((z) => z === raw) ?? DEFAULT;
}

/** One level closer (towards the day). */
export function zoomIn(zoom: Zoom): Zoom {
  return ZOOMS[Math.min(ZOOMS.length - 1, ZOOMS.indexOf(zoom) + 1)]!;
}

/** One level wider (towards the year). */
export function zoomOut(zoom: Zoom): Zoom {
  return ZOOMS[Math.max(0, ZOOMS.indexOf(zoom) - 1)]!;
}

/** The same address at `zoom`; every other key stays. */
export function zoomQuery(url: Pick<URL, 'pathname' | 'search'>, zoom: Zoom): string {
  const params = new URLSearchParams(url.search);
  if (zoom === DEFAULT) params.delete(KEY);
  else params.set(KEY, zoom);
  const q = params.toString();
  return `${url.pathname}${q ? `?${q}` : ''}`;
}
