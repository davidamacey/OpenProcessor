/**
 * The map's centre and zoom as two address terms (`center=<lng>,<lat>&zoom=<z>`), so a place on
 * the map survives Back, a reload and a shared link. The address is written with SvelteKit's
 * `replaceState` (https://svelte.dev/docs/kit/shallow-routing) as the map moves, so panning adds
 * no history entries; a drill-down from the map (a cell, a pin) is a normal navigation, and Back
 * returns to the entry that carries the position the map was left at.
 */
export interface MapPosition {
  center: [number, number];
  zoom: number;
}

const CENTER_KEY = 'center';
const ZOOM_KEY = 'zoom';
/** Four places of longitude and latitude are about ten metres. */
const CENTER_PLACES = 4;
const ZOOM_PLACES = 2;

const round = (v: number, places: number): number => Number(v.toFixed(places));

/** The position the address carries; null without a whole, valid one. */
export function positionOf(params: Pick<URLSearchParams, 'get'>): MapPosition | null {
  const rawCenter = params.get(CENTER_KEY);
  const rawZoom = params.get(ZOOM_KEY);
  if (rawCenter === null || rawZoom === null) return null;
  const parts = rawCenter.split(',');
  if (parts.length !== 2 || rawZoom.trim() === '') return null;
  const [lng, lat] = parts.map(Number);
  const zoom = Number(rawZoom);
  const valid =
    Number.isFinite(lng) &&
    Number.isFinite(lat) &&
    Number.isFinite(zoom) &&
    Math.abs(lng) <= 180 &&
    Math.abs(lat) <= 90 &&
    zoom >= 0;
  return valid ? { center: [lng, lat], zoom } : null;
}

/** A copy of `url` that carries `position`. */
export function withPosition(url: URL, position: MapPosition): URL {
  const next = new URL(url);
  const [lng, lat] = position.center;
  next.searchParams.set(
    CENTER_KEY,
    `${round(lng, CENTER_PLACES)},${round(lat, CENTER_PLACES)}`,
  );
  next.searchParams.set(ZOOM_KEY, String(round(position.zoom, ZOOM_PLACES)));
  return next;
}
