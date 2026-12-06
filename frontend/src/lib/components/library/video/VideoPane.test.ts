/**
 * The viewer's video pane: loading, failed with retry, the player with its served poster and
 * tracks, the analysis words, the moments only when a search opened it, the people, and the map
 * link only for a video with a track.
 */
import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { VideoDetail } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import VideoPane from './VideoPane.svelte';

const api = vi.hoisted(() => ({
  getVideo: vi.fn(),
  getPlayback: vi.fn(),
  postPlayback: vi.fn(),
  getVideoMoments: vi.fn(),
  getVideoPeople: vi.fn(),
}));
vi.mock('$lib/api_libraryVideo', () => api);

const detail = (over: Partial<VideoDetail> = {}): VideoDetail => ({
  image_id: 'i1',
  file_name: 'beach.mp4',
  folder: 'Trips',
  taken_local: null,
  start_utc: null,
  duration_s: 62,
  start_offset_s: null,
  width: 1920,
  height: 1080,
  rotation_deg: 0,
  frame_rate: 30,
  bitrate_bps: 1,
  codec_label: null,
  file_path: '/curation/projects/p/library/videos/i1/file',
  probe_types: [],
  has_track: false,
  track_id: null,
  analysis: null,
  poster_url: '/curation/projects/p/images/i1/thumbnail',
  storyboard_url: '/curation/projects/p/library/videos/i1/storyboard.vtt',
  captions: [],
  trim: null,
  highlight: null,
  objects: [],
  transcript: { state: 'none', words: '' },
  ...over,
});
const q = (el: HTMLElement, id: string) => el.querySelector(`[data-testid="${id}"]`);

beforeEach(() => {
  for (const fn of Object.values(api)) fn.mockReset();
  api.getPlayback.mockResolvedValue({
    mode: 'none',
    state: 'unavailable',
    media: null,
    url: null,
    mime: null,
    ready_s: null,
    duration_s: null,
    retry_after_s: null,
    can_retry: false,
    note: 'This video cannot be played here.',
  });
  api.getVideoPeople.mockResolvedValue({ image_id: 'i1', people: [], note: '' });
  api.getVideoMoments.mockResolvedValue({
    image_id: 'i1',
    q: 'x',
    moments: [],
    note: 'None.',
  });
});

describe('VideoPane', () => {
  it('shows a skeleton of the player while the video is read, then the player', async () => {
    api.getVideo.mockResolvedValue(detail());
    const el = mountUi(VideoPane, { imageId: 'i1' });
    expect(q(el, 'video-pane-loading')).not.toBeNull();
    await vi.waitFor(() => expect(q(el, 'video-player')).not.toBeNull());
    expect(api.getVideo.mock.calls[0]![0]).toBe('i1');
    expect(q(el, 'video-pane-loading')).toBeNull();
  });

  it('shows the failure with a retry that reads the video again', async () => {
    api.getVideo.mockRejectedValueOnce(new Error('boom'));
    const el = mountUi(VideoPane, { imageId: 'i1' });
    await vi.waitFor(() => expect(el.textContent).toContain('This video did not load'));
    api.getVideo.mockResolvedValue(detail());
    [...el.querySelectorAll('button')]
      .find((b) => b.textContent?.includes('Retry'))!
      .click();
    await vi.waitFor(() => expect(q(el, 'video-player')).not.toBeNull());
  });

  it('says the served analysis words while the video is analyzed', async () => {
    api.getVideo.mockResolvedValue(
      detail({
        analysis: {
          state: 'analysing',
          words: 'Analyzing this video.',
          progress: 0.5,
          windows_done: 1,
          windows_total: 2,
          eta_words: null,
          poster_t_s: null,
          refusal: null,
          analysed_at: null,
        },
      }),
    );
    const el = mountUi(VideoPane, { imageId: 'i1' });
    await vi.waitFor(() =>
      expect(q(el, 'video-analysis-words')!.textContent).toBe('Analyzing this video.'),
    );
  });

  it('lists the moments only for the words of a search', async () => {
    api.getVideo.mockResolvedValue(detail());
    const plain = mountUi(VideoPane, { imageId: 'i1' });
    await vi.waitFor(() => expect(q(plain, 'video-player')).not.toBeNull());
    expect(q(plain, 'video-moments')).toBeNull();
    const searched = mountUi(VideoPane, { imageId: 'i1', q: 'kids on the beach' });
    await vi.waitFor(() => expect(q(searched, 'video-moments')).not.toBeNull());
    expect(api.getVideoMoments.mock.calls[0]!.slice(0, 2)).toEqual([
      'i1',
      'kids on the beach',
    ]);
  });

  it('links to the map page only for a video with a track', async () => {
    api.getVideo.mockResolvedValue(detail({ has_track: true, track_id: 't1' }));
    const mapped = mountUi(VideoPane, { imageId: 'i 1' });
    await vi.waitFor(() => expect(q(mapped, 'video-on-map-link')).not.toBeNull());
    expect(q(mapped, 'video-on-map-link')!.getAttribute('href')).toContain(
      '/library/videos/i%201',
    );
    api.getVideo.mockResolvedValue(detail());
    const plain = mountUi(VideoPane, { imageId: 'i2' });
    await vi.waitFor(() => expect(q(plain, 'video-player')).not.toBeNull());
    expect(q(plain, 'video-on-map-link')).toBeNull();
  });
});
