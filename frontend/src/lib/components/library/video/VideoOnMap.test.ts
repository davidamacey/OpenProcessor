/**
 * The video beside its route: while the video is analyzed it is read again, so the progress
 * moves, and the panels are read once more when the run ends.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { VideoDetail } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import VideoOnMap from './VideoOnMap.svelte';

const api = vi.hoisted(() => ({
  getVideo: vi.fn(),
  getVideoTrack: vi.fn(),
  getPlayback: vi.fn(),
  postPlayback: vi.fn(),
  getVideoPeople: vi.fn(),
  getVideoPlates: vi.fn(),
  getVideoRedaction: vi.fn(),
}));
vi.mock('$lib/api_libraryVideo', () => api);
vi.mock('$lib/library/mapMetaStore.svelte', () => ({
  MapMetaStore: class {
    status = 'ready';
    meta = { available: false };
    error = null;
    load() {
      return Promise.resolve();
    }
    dispose() {}
  },
}));

const video = (state: string, progress: number) =>
  ({
    image_id: 'i1',
    file_name: 'walk.mp4',
    duration_s: 60,
    width: 1920,
    height: 1080,
    probe_types: [],
    captions: [],
    analysis: { state, words: `Served: ${state}.`, progress },
  }) as unknown as VideoDetail;

beforeEach(() => {
  vi.useFakeTimers();
  for (const fn of Object.values(api)) fn.mockReset();
  api.getPlayback.mockResolvedValue({
    mode: 'none',
    state: 'unavailable',
    note: 'Cannot be played.',
  });
  api.getVideoRedaction.mockResolvedValue({
    interval_s: 2,
    spans: [],
    pending: false,
    next_from_s: null,
  });
  api.getVideoPeople.mockResolvedValue({ image_id: 'i1', people: [], note: '' });
  api.getVideoPlates.mockResolvedValue({ tracks: [] });
  api.getVideoTrack.mockResolvedValue({
    state: 'none',
    segments: [],
    no_map_title: 'No map',
    no_map_note: '',
    source_label: null,
  });
});
afterEach(() => void vi.useRealTimers());

describe('VideoOnMap', () => {
  it('moves the analysis bar and reads the panels again when the run ends', async () => {
    api.getVideo.mockResolvedValue(video('analysing', 0.6));
    const el = mountUi(VideoOnMap, { video: video('analysing', 0.12), imageId: 'i1' });
    const bar = () =>
      el
        .querySelector('[data-testid=video-analysis-progress]')
        ?.getAttribute('aria-valuenow');
    await vi.advanceTimersByTimeAsync(100);
    expect(bar()).toBe('60');
    api.getVideo.mockResolvedValue(video('done', 1));
    await vi.advanceTimersByTimeAsync(5000);
    expect(el.querySelector('[data-testid=video-analysis]')).toBeNull();
    expect(api.getVideoPeople).toHaveBeenCalledTimes(2);
    expect(api.getVideoTrack).toHaveBeenCalledTimes(1);
  });
});
