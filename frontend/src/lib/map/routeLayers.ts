/**
 * The GPS tracks and the videos on the library map (MapLibre GL JS,
 * https://maplibre.org/maplibre-gl-js/docs/): one GeoJSON source of the served routes, a line layer for
 * the tracks and a circle layer for the videos that have one. The geometry and the words are the
 * server's (`GET {L}/map/routes`); a click on a video marker is reported, and the host opens the video
 * page, which plays it beside its route.
 */
import type { GeoJSONSource, Map as MapLibreMap, Popup } from 'maplibre-gl';
import type { MapRouteCollection } from '$lib/types_map';

export const ROUTES_SOURCE = 'routes';
export const ROUTE_LINES = 'route-lines';
export const ROUTE_VIDEOS = 'route-videos';

/** What a GeoJSON source takes; the served routes are already a FeatureCollection. */
type GeoData = Parameters<GeoJSONSource['setData']>[0];

const EMPTY: MapRouteCollection = {
  type: 'FeatureCollection',
  features: [],
  truncated: false,
};

/** Adds the routes source and its two layers, below the layers added after it. */
export function addRouteLayers(
  map: MapLibreMap,
  routes: MapRouteCollection | null,
): void {
  map.addSource(ROUTES_SOURCE, { type: 'geojson', data: (routes ?? EMPTY) as GeoData });
  map.addLayer({
    id: ROUTE_LINES,
    type: 'line',
    source: ROUTES_SOURCE,
    filter: ['==', ['get', 'kind'], 'track'],
    layout: { 'line-join': 'round', 'line-cap': 'round' },
    paint: { 'line-color': '#34d399', 'line-width': 3, 'line-opacity': 0.9 },
  });
  map.addLayer({
    id: ROUTE_VIDEOS,
    type: 'circle',
    source: ROUTES_SOURCE,
    filter: ['==', ['get', 'kind'], 'video'],
    paint: {
      'circle-radius': 9,
      'circle-color': '#f59e0b',
      'circle-stroke-width': 2.5,
      'circle-stroke-color': '#ffffff',
    },
  });
}

/** Shows the served routes; a no-op until the layers exist. */
export function pushRoutes(
  map: MapLibreMap | null,
  routes: MapRouteCollection | null,
): void {
  const source = map?.getSource(ROUTES_SOURCE) as GeoJSONSource | undefined;
  source?.setData((routes ?? EMPTY) as GeoData);
}

/** The video of a clicked feature of the video layer, or null. */
export function videoOf(
  properties: Record<string, unknown> | null | undefined,
): string | null {
  const id = properties?.image_id;
  return typeof id === 'string' && id !== '' ? id : null;
}

/** The pointer and the title over a video marker. */
export function wireRouteHover(map: MapLibreMap, popup: Popup): void {
  map.on('mouseenter', ROUTE_VIDEOS, (e) => {
    map.getCanvas().style.cursor = 'pointer';
    const feature = e.features?.[0];
    if (!feature) return;
    const at = (feature.geometry as unknown as { coordinates: [number, number] })
      .coordinates;
    popup
      .setLngLat(at)
      .setText(`Play: ${String(feature.properties?.title ?? 'video')}`)
      .addTo(map);
  });
  map.on('mouseleave', ROUTE_VIDEOS, () => {
    map.getCanvas().style.cursor = '';
    popup.remove();
  });
}
