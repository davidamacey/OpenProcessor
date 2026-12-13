import { beforeEach, describe, expect, it, vi } from 'vitest';
import { setScopedPrefix } from '$lib/api';
import {
  getVehicle,
  getVehicleMap,
  getVehicleNearby,
  getVehicleSightings,
  getVehicleTogether,
  getVehicles,
} from '$lib/api_libraryVehicles';

const fetchMock = vi.fn();
const json = (body: unknown): Response =>
  new Response(JSON.stringify(body), {
    status: 200,
    headers: { 'content-type': 'application/json' },
  });
const call = (n = 0) => {
  const [url] = fetchMock.mock.calls[n] as [string];
  return new URL(url, 'http://x');
};
const L = '/curation/projects/holiday/library';

beforeEach(() => {
  fetchMock.mockReset();
  fetchMock.mockImplementation(() => Promise.resolve(json({})));
  vi.stubGlobal('fetch', fetchMock);
  setScopedPrefix('/curation/projects/holiday');
});

describe('the vehicles list', () => {
  it('asks for no sort by default and for no match kind without a search', async () => {
    await getVehicles({ cursor: null, q: '', match: 'fuzzy', sort: null });
    const url = call();
    expect(url.pathname).toBe(`${L}/vehicles`);
    expect(url.searchParams.has('sort')).toBe(false);
    expect(url.searchParams.has('q')).toBe(false);
    expect(url.searchParams.has('match')).toBe(false);
  });

  it('sends the search, its match kind, the picked sort and the cursor', async () => {
    await getVehicles({ cursor: 'c2', q: 'AB1', match: 'fuzzy', sort: 'closest' });
    const p = call().searchParams;
    expect([p.get('q'), p.get('match'), p.get('sort'), p.get('cursor')]).toEqual([
      'AB1',
      'fuzzy',
      'closest',
      'c2',
    ]);
  });
});

describe('what is seen of one vehicle', () => {
  it('reads the vehicle and its map by the encoded id', async () => {
    await getVehicle('A/B');
    await getVehicleMap('A/B');
    expect(call(0).pathname).toBe(`${L}/vehicles/A%2FB`);
    expect(call(1).pathname).toBe(`${L}/vehicles/A%2FB/map`);
  });

  it('reads the sightings with their order, days and cursor, and never the deleted photos route', async () => {
    await getVehicleSightings('v1', {
      cursor: 'c2',
      order: 'oldest',
      from: '2024-03-01T00:00:00Z',
      to: null,
    });
    const url = call();
    expect(url.pathname).toBe(`${L}/vehicles/v1/sightings`);
    const p = url.searchParams;
    expect([p.get('order'), p.get('from'), p.get('cursor'), p.get('limit')]).toEqual([
      'oldest',
      '2024-03-01T00:00:00Z',
      'c2',
      '100',
    ]);
    expect(p.has('to')).toBe(false);
  });

  it('reads the plates seen together within a window and nearby within a radius', async () => {
    await getVehicleTogether('v1', { cursor: null, window_s: 300 });
    await getVehicleNearby('v1', { cursor: 'c3', radius_m: 500 });
    expect(call(0).pathname).toBe(`${L}/vehicles/v1/together`);
    expect(call(0).searchParams.get('window_s')).toBe('300');
    expect(call(1).pathname).toBe(`${L}/vehicles/v1/nearby`);
    expect(call(1).searchParams.get('radius_m')).toBe('500');
    expect(call(1).searchParams.get('cursor')).toBe('c3');
  });
});
