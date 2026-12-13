/** The map of a plate: the served drives are drawn as lines and places, the served sentence stands for an empty map, and no map for the library or a failed read says so. MapLibre needs WebGL2, which jsdom has not, so the map is a small stand-in that records what is drawn. */
import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { VehicleMap } from '$contracts/ts/libraryWire';
import { mapMeta } from '$lib/test/fixtures/mapMeta';
import { mountUi } from '$lib/test/mountUi';
import VehicleMapView from './VehicleMap.svelte';

const world = vi.hoisted(() => ({
  sources: new Map<string, unknown>(),
  layers: [] as string[],
  bounds: null as number[] | null,
  removed: 0,
  noWebgl: false,
}));
const api = vi.hoisted(() => ({ getVehicleMap: vi.fn(), getLibraryMapMeta: vi.fn() }));
vi.mock('$lib/api_libraryVehicles', () => ({ getVehicleMap: api.getVehicleMap }));
vi.mock('$lib/api_map', () => ({ getLibraryMapMeta: api.getLibraryMapMeta }));
vi.mock('$components/library/places/mapSetup', () => ({
  tokenColour: () => 'rgb(0, 0, 0)',
  createMap: (
    _box: HTMLElement,
    _meta: unknown,
    bounds: number[],
    onNoWebgl: () => void,
  ) => {
    world.bounds = bounds;
    if (world.noWebgl) {
      onNoWebgl();
      return null;
    }
    const map = {
      on: (type: string, fn: () => void) => {
        if (type === 'load') queueMicrotask(fn);
      },
      addSource: (id: string, source: { data: unknown }) =>
        world.sources.set(id, source.data),
      addLayer: (layer: { id: string }) => world.layers.push(layer.id),
      remove: () => (world.removed += 1),
    };
    return map;
  },
}));

const pt = (
  lat: number,
  lon: number,
  seen_utc: string | null = '2024-03-02T08:00:00',
) => ({
  lat,
  lon,
  seen_utc,
  sighting_id: `p.c.${lat}`,
});
const served = (over: Partial<VehicleMap> = {}): VehicleMap => ({
  vehicle_id: 'v1',
  segments: [[pt(38.7, -9.2), pt(38.8, -9.1)], [pt(41, -8, '2024-03-09T10:00:00')]],
  thinned: false,
  note: null,
  ...over,
});

beforeEach(() => {
  api.getVehicleMap.mockReset();
  api.getLibraryMapMeta.mockReset();
  api.getLibraryMapMeta.mockResolvedValue(mapMeta());
  world.sources.clear();
  world.layers.length = 0;
  world.removed = 0;
  world.noWebgl = false;
});

describe('VehicleMap', () => {
  it('draws each drive as a line and every place as a dot, and says what it shows', async () => {
    api.getVehicleMap.mockResolvedValue(served({ thinned: true }));
    const el = mountUi(VehicleMapView, { vehicleId: 'v1' });
    await vi.waitFor(() => expect(world.layers).toEqual(['drives', 'places']));
    const lines = world.sources.get('drives') as {
      features: { geometry: { coordinates: number[][] } }[];
    };
    expect(lines.features).toHaveLength(1);
    expect(lines.features[0]!.geometry.coordinates[0]).toEqual([-9.2, 38.7]);
    expect(
      (world.sources.get('places') as { features: unknown[] }).features,
    ).toHaveLength(3);
    expect(world.bounds).toEqual([-9.2, 38.7, -8, 41]);
    const summary = el.querySelector('[data-testid="vehicle-map-summary"]')!.textContent!;
    expect(summary).toContain('2 drives, 3 places');
    expect(summary).toContain('left out');
  });

  it('says the served sentence when the map is empty', async () => {
    api.getVehicleMap.mockResolvedValue(
      served({ segments: [], note: 'This library keeps no positions.' }),
    );
    const el = mountUi(VehicleMapView, { vehicleId: 'v1' });
    await vi.waitFor(() =>
      expect(el.textContent).toContain('This library keeps no positions.'),
    );
    expect(world.layers).toEqual([]);
  });

  it('says there is no map for a library whose map is off, and still draws nothing', async () => {
    api.getLibraryMapMeta.mockResolvedValue(mapMeta({ available: false }));
    api.getVehicleMap.mockResolvedValue(served());
    const el = mountUi(VehicleMapView, { vehicleId: 'v1' });
    await vi.waitFor(() => expect(el.textContent).toContain('No map for this library'));
    expect(world.layers).toEqual([]);
  });

  it('says so when the browser cannot start WebGL2', async () => {
    world.noWebgl = true;
    api.getVehicleMap.mockResolvedValue(served());
    const el = mountUi(VehicleMapView, { vehicleId: 'v1' });
    await vi.waitFor(() =>
      expect(el.querySelector('[data-testid="map-webgl-unsupported"]')).not.toBeNull(),
    );
  });

  it('shows a failed read with a retry', async () => {
    api.getVehicleMap.mockRejectedValueOnce(new Error('boom'));
    const el = mountUi(VehicleMapView, { vehicleId: 'v1' });
    await vi.waitFor(() => expect(el.textContent).toContain('The map did not load'));
    api.getVehicleMap.mockResolvedValue(served());
    [...el.querySelectorAll('button')]
      .find((b) => /try again|retry/i.test(b.textContent ?? ''))!
      .click();
    await vi.waitFor(() => expect(world.layers).toEqual(['drives', 'places']));
  });
});
