/**
 * The MapLibre GL JS set-up every route map of the library shares (docs
 * https://maplibre.org/maplibre-gl-js/docs/): the worker file, the basemap from the tile address the
 * server gives, the zoom control, a WebGL2 failure that is reported instead of thrown, the served line
 * drawn in a token colour, and token colours read as MapLibre wants them.
 */
import {
  GPUInitializationError,
  Map as MapLibreMap,
  NavigationControl,
  setWorkerUrl,
  type GeoJSONSource,
} from 'maplibre-gl';
// MapLibre 6 looks for its worker file next to the bundled library chunk, where Vite does
// not emit it; handing Vite the file makes the build copy it and gives its served URL.
import workerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?url';
import 'maplibre-gl/dist/maplibre-gl.css';
import type { MapMeta } from '$lib/types_map';

/** What a GeoJSON source takes; a served line is already a GeoJSON LineString. */
type GeoData = Parameters<GeoJSONSource['setData']>[0];

/** A box of served points: west, south, east, north. */
export type MapBounds = readonly [number, number, number, number];

/** A colour token of app.css as MapLibre reads it (it takes `rgb(r, g, b)`). */
export function tokenColour(name: string): string {
  const raw = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const parts = raw.match(/\d+(\.\d+)?/g);
  return parts && parts.length >= 3 ? `rgb(${parts.slice(0, 3).join(',')})` : raw;
}

/**
 * A map in `container` showing `bounds`, with the basemap from `meta`. Returns null when the
 * browser cannot start WebGL2 (also when it fails later, on a tile or style error) and calls
 * `onNoWebgl` once per such failure; any other error is thrown.
 */
export function createMap(
  container: HTMLElement,
  meta: MapMeta,
  bounds: MapBounds,
  onNoWebgl: () => void,
): MapLibreMap | null {
  setWorkerUrl(workerUrl);
  const [west, south, east, north] = bounds;
  let map: MapLibreMap;
  try {
    map = new MapLibreMap({
      container,
      style: {
        version: 8,
        sources: {
          basemap: {
            type: 'raster',
            tiles: [meta.tile_url],
            tileSize: 256,
            attribution: meta.tile_attribution,
          },
        },
        layers: [{ id: 'basemap', type: 'raster', source: 'basemap' }],
      },
      bounds: [
        [west, south],
        [east, north],
      ],
      fitBoundsOptions: { padding: 48, maxZoom: Math.max(1, meta.max_zoom - 2) },
      maxZoom: meta.max_zoom + 3,
    });
  } catch (err) {
    if (!(err instanceof GPUInitializationError)) throw err;
    onNoWebgl();
    return null;
  }
  map.addControl(new NavigationControl({ showCompass: false }), 'top-right');
  map.on('error', (e) => {
    if (e.error instanceof GPUInitializationError) onNoWebgl();
  });
  return map;
}

/** Draws a served GeoJSON line as source and layer `id`, in the colour of token `colourToken`. */
export function addRouteLine(
  map: MapLibreMap,
  id: string,
  geometry: unknown,
  colourToken: string,
  width: number,
): void {
  map.addSource(id, {
    type: 'geojson',
    data: { type: 'Feature', properties: {}, geometry } as GeoData,
  });
  map.addLayer({
    id,
    type: 'line',
    source: id,
    layout: { 'line-join': 'round', 'line-cap': 'round' },
    paint: { 'line-color': tokenColour(colourToken), 'line-width': width },
  });
}
