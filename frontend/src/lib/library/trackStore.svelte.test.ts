import { describe, expect, it, vi } from 'vitest';
import type { Track, TrackPoint } from '$contracts/ts/libraryWire';
import { TrackStore } from '$lib/library/trackStore.svelte';

const point = (i: number): TrackPoint => ({
  t_utc: `2019-06-14T08:${String(i).padStart(2, '0')}:00Z`,
  lat: 38.7 + i / 1000,
  lon: -9.1,
  alt_m: null,
  speed_mps: null,
});

function page(from: number, to: number, next: string | null): Track {
  return {
    track_id: 't1',
    title: 'GPS track of June 14, 2019',
    source_kind: 'gpx',
    source_label: 'GPX file',
    device: null,
    file_name: 'lisbon.gpx',
    start_utc: '2019-06-14T08:00:00Z',
    end_utc: '2019-06-14T08:59:00Z',
    n_points: 6,
    bbox: [-9.2, 38.7, -9.1, 38.8],
    image_id: null,
    line: { type: 'LineString', coordinates: [] },
    points: Array.from({ length: to - from }, (_, i) => point(from + i)),
    next_points_cursor: next,
    photos_along: [],
  };
}

describe('the track store', () => {
  it('is ready after the first page and fills in the other pages after it', async () => {
    const read = vi
      .fn()
      .mockResolvedValueOnce(page(0, 2, 'c2'))
      .mockResolvedValueOnce(page(2, 4, 'c3'))
      .mockResolvedValueOnce(page(4, 6, null));
    const store = new TrackStore(read);
    const loading = store.load('t1');
    await vi.waitFor(() => expect(store.status).toBe('ready'));
    expect(store.points.length).toBeGreaterThanOrEqual(2);
    await loading;
    expect(store.points).toHaveLength(6);
    expect(store.morePoints).toBe(false);
    expect(read.mock.calls.map((c) => c[1])).toEqual([null, 'c2', 'c3']);
  });

  it('keeps what it has when a later page fails, and says so', async () => {
    const read = vi
      .fn()
      .mockResolvedValueOnce(page(0, 2, 'c2'))
      .mockRejectedValueOnce(new Error('later page failed'));
    const store = new TrackStore(read);
    await store.load('t1');
    expect(store.status).toBe('ready');
    expect(store.points).toHaveLength(2);
    expect(store.pointsError).not.toBeNull();
  });

  it('fails when the first page fails', async () => {
    const store = new TrackStore(vi.fn().mockRejectedValue(new Error('gone')));
    await store.load('t1');
    expect(store.status).toBe('failed');
    expect(store.track).toBeNull();
  });

  it('stops asking at the page limit', async () => {
    const read = vi.fn().mockImplementation(() => Promise.resolve(page(0, 1, 'again')));
    const store = new TrackStore(read, 3);
    await store.load('t1');
    expect(read).toHaveBeenCalledTimes(3);
    expect(store.morePoints).toBe(true);
  });
});
