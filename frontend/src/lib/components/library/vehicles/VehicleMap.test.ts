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
  clicks: [] as ((e: unknown) => void)[],
  goto: vi.fn(),
}));
vi.mock('$app/navigation', () => ({ goto: world.goto }));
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
      on: (type: string, layerOrFn: string | (() => void), fn?: (e: unknown) => void) => {
        if (type === 'load') queueMicrotask(layerOrFn as () => void);
        if (type === 'click' && layerOrFn === 'places') world.clicks.push(fn!);
      },
      getCanvas: () => ({ style: {} }),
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
  open: { image_id: `img${lat}`, t: lat === 41 ? 12 : null },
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
  world.clicks.length = 0;
  world.goto.mockReset();
});

describe('VehicleMap', () => {
  it('draws each drive as a line and every place as a dot, and says what it shows', async () => {
    api.getVehicleMap.mockResolvedValue(served({ thinned: true }));
    const el = mountUi(VehicleMapView, { vehicleId: 'v1', plate: 'AB-123-CD' });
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

  it('opens what the server says a place opens: the photo, or the video at the second the vehicle came into view', async () => {
    api.getVehicleMap.mockResolvedValue(served());
    mountUi(VehicleMapView, { vehicleId: 'v1', plate: 'AB-123-CD' });
    await vi.waitFor(() => expect(world.clicks).toHaveLength(1));
    const features = (
      world.sources.get('places') as { features: { properties: unknown }[] }
    ).features;
    world.clicks[0]!({ features: [features[0]] });
    world.clicks[0]!({ features: [features[2]] });
    const [photo, video] = world.goto.mock.calls.map(
      (c) => new URL(c[0] as string, 'http://x'),
    );
    expect(photo!.pathname).toContain('/library/photo/img38.7');
    expect(photo!.searchParams.has('t')).toBe(false);
    expect(photo!.searchParams.get('plate_text')).toBe('AB-123-CD');
    expect(video!.pathname).toContain('/library/photo/img41');
    expect(video!.searchParams.get('t')).toBe('12');
  });

  it('says the served sentence when the map is empty', async () => {
    api.getVehicleMap.mockResolvedValue(
      served({ segments: [], note: 'This library keeps no positions.' }),
    );
    const el = mountUi(VehicleMapView, { vehicleId: 'v1', plate: 'AB-123-CD' });
    await vi.waitFor(() =>
      expect(el.textContent).toContain('This library keeps no positions.'),
    );
    expect(world.layers).toEqual([]);
  });

  it('says there is no map for a library whose map is off, and still draws nothing', async () => {
    api.getLibraryMapMeta.mockResolvedValue(mapMeta({ available: false }));
    api.getVehicleMap.mockResolvedValue(served());
    const el = mountUi(VehicleMapView, { vehicleId: 'v1', plate: 'AB-123-CD' });
    await vi.waitFor(() => expect(el.textContent).toContain('No map for this library'));
    expect(world.layers).toEqual([]);
  });

  it('says so when the browser cannot start WebGL2', async () => {
    world.noWebgl = true;
    api.getVehicleMap.mockResolvedValue(served());
    const el = mountUi(VehicleMapView, { vehicleId: 'v1', plate: 'AB-123-CD' });
    await vi.waitFor(() =>
      expect(el.querySelector('[data-testid="map-webgl-unsupported"]')).not.toBeNull(),
    );
  });

  it('shows a failed read with a retry', async () => {
    api.getVehicleMap.mockRejectedValueOnce(new Error('boom'));
    const el = mountUi(VehicleMapView, { vehicleId: 'v1', plate: 'AB-123-CD' });
    await vi.waitFor(() => expect(el.textContent).toContain('The map did not load'));
    api.getVehicleMap.mockResolvedValue(served());
    [...el.querySelectorAll('button')]
      .find((b) => /try again|retry/i.test(b.textContent ?? ''))!
      .click();
    await vi.waitFor(() => expect(world.layers).toEqual(['drives', 'places']));
  });
});
