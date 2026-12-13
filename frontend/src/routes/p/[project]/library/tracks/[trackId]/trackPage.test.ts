import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import type { Track } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import TrackPage from './+page.svelte';

const getTrack = vi.fn();
vi.mock('$lib/api_libraryPlaces', () => ({
  getTrack: (...a: unknown[]) => getTrack(...a),
}));
vi.mock('$lib/api_map', () => ({
  getLibraryMapMeta: vi.fn().mockResolvedValue({ available: false }),
}));
vi.mock('$lib/api_libraryVideo', () => ({
  getTrackVideos: vi.fn().mockResolvedValue({ videos: [], next_cursor: null }),
}));
vi.mock('$app/state', () => ({
  page: { params: { trackId: 't1' }, url: new URL('http://x/') },
}));
vi.mock('$app/navigation', () => ({ goto: vi.fn() }));
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));
// The map and the slider are their own tests (and need a canvas); the header chips do not.
vi.mock('$components/library/places/TrackMap.svelte', () => ({ default: () => {} }));
vi.mock('$components/library/places/TrackTimeSlider.svelte', () => ({
  default: () => {},
}));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const track = (over: Partial<Track> = {}): Track => ({
  track_id: 't1',
  title: 'Morning run',
  source_kind: 'gpx',
  source_label: 'GPX file',
  device: null,
  file_name: 'run.gpx',
  start_utc: '2024-06-14T08:00:00Z',
  end_utc: '2024-06-14T09:00:00Z',
  n_points: 0,
  bbox: [0, 0, 0, 0],
  image_id: null,
  line: { type: 'LineString', coordinates: [] } as unknown as Track['line'],
  points: [],
  next_points_cursor: null,
  photos_along: [],
  ...over,
});

beforeEach(() => getTrack.mockReset());

describe('track page header chips', () => {
  it('names the program or device that made the track beside the source, with a tooltip saying what it is', async () => {
    getTrack.mockResolvedValue(track({ device: 'gpmf-parser hero8.mp4' }));
    const el = mountUi(TrackPage);
    await settle();
    const chips = [...el.querySelectorAll('header .chip')];
    expect(chips.map((c) => c.textContent!.trim())).toEqual([
      'GPX file',
      'Made by gpmf-parser hero8.mp4',
    ]);
    expect(chips[1]!.getAttribute('title')).toBe(
      'The program or device named in the file as the one that made it',
    );
  });

  it('draws no Made by chip when the file names no device', async () => {
    getTrack.mockResolvedValue(track({ device: null }));
    const el = mountUi(TrackPage);
    await settle();
    expect(
      [...el.querySelectorAll('header .chip')].map((c) => c.textContent!.trim()),
    ).toEqual(['GPX file']);
  });
});

describe('photos along the track', () => {
  it('shows each photo as its picture with the time it was taken', async () => {
    getTrack.mockResolvedValue(
      track({
        photos_along: [
          {
            image_id: 'p1',
            thumbnail_url: '/served/images/p1/thumbnail?c=ab',
            taken_utc: '2024-06-14T08:30:00Z',
            lat: 1,
            lon: 2,
            redact: [],
            redact_pending: false,
          },
        ],
      }),
    );
    const el = mountUi(TrackPage);
    await settle();
    const entry = el.querySelector('[data-testid="photo-along"]')!;
    expect(entry.querySelector('img')!.getAttribute('src')).toContain(
      '/served/images/p1/thumbnail?c=ab',
    );
    expect(entry.textContent).toContain('Photo taken');
  });

  it('covers a photo whose boxes are pending and draws the boxes of one that carries them', async () => {
    getTrack.mockResolvedValue(
      track({
        photos_along: [
          {
            image_id: 'p1',
            thumbnail_url: '/served/images/p1/thumbnail?c=ab',
            taken_utc: '2024-06-14T08:30:00Z',
            lat: 1,
            lon: 2,
            redact: [],
            redact_pending: true,
          },
          {
            image_id: 'p2',
            thumbnail_url: '/served/images/p2/thumbnail?c=cd',
            taken_utc: '2024-06-14T08:31:00Z',
            lat: 1,
            lon: 2,
            redact: [{ kind: 'plate', style: 'cover', box: [0.3, 0.6, 0.5, 0.7] }],
            redact_pending: false,
          },
        ],
      }),
    );
    const el = mountUi(TrackPage);
    await settle();
    const [pending, covered] = [...el.querySelectorAll('[data-testid="photo-along"]')];
    expect(pending!.querySelector('[data-testid="redact-pending"]')).not.toBeNull();
    const img = covered!.querySelector('img')!;
    Object.defineProperty(img, 'naturalWidth', { value: 1000 });
    Object.defineProperty(img, 'naturalHeight', { value: 1000 });
    img.dispatchEvent(new Event('load'));
    flushSync();
    expect(covered!.querySelectorAll('[data-testid="redact-box"]')).toHaveLength(1);
  });
});
