/**
 * The route layers draw the served routes as they are: tracks as lines, videos with a track as markers,
 * and a click on a marker names the video.
 */
import { describe, expect, it, vi } from 'vitest';
import type { Map as MapLibreMap } from 'maplibre-gl';
import {
  addRouteLayers,
  pushRoutes,
  ROUTE_LINES,
  ROUTE_VIDEOS,
  ROUTES_SOURCE,
  videoOf,
} from './routeLayers';
import type { MapRouteCollection } from '$lib/types_map';

const ROUTES: MapRouteCollection = {
  type: 'FeatureCollection',
  truncated: false,
  features: [],
};

function fakeMap() {
  const source = { setData: vi.fn() };
  const map = {
    addSource: vi.fn(),
    addLayer: vi.fn(),
    getSource: vi.fn((id: string) => (id === ROUTES_SOURCE ? source : undefined)),
  };
  return { map: map as unknown as MapLibreMap, calls: map, source };
}

describe('route layers', () => {
  it('draws the tracks as a line layer and the videos as a circle layer of one source', () => {
    const { map, calls } = fakeMap();
    addRouteLayers(map, ROUTES);
    expect(calls.addSource).toHaveBeenCalledWith(
      ROUTES_SOURCE,
      expect.objectContaining({ type: 'geojson', data: ROUTES }),
    );
    const layers = calls.addLayer.mock.calls.map(([l]) => l);
    expect(layers.map((l) => [l.id, l.type, l.filter[2]])).toEqual([
      [ROUTE_LINES, 'line', 'track'],
      [ROUTE_VIDEOS, 'circle', 'video'],
    ]);
  });

  it('shows served routes in place and an empty set for none', () => {
    const { map, source } = fakeMap();
    pushRoutes(map, ROUTES);
    pushRoutes(map, null);
    expect(source.setData.mock.calls[0][0]).toBe(ROUTES);
    expect(source.setData.mock.calls[1][0]).toMatchObject({ features: [] });
    expect(() => pushRoutes(null, ROUTES)).not.toThrow();
  });

  it('names the video of a marker and nothing for a line', () => {
    expect(videoOf({ kind: 'video', image_id: 'abc' })).toBe('abc');
    expect(videoOf({ kind: 'track', image_id: null })).toBeNull();
    expect(videoOf(undefined)).toBeNull();
  });
});
