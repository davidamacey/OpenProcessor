import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { PlaybackPlan, PlaybackQuery } from '$contracts/ts/libraryWire';

const getVideo = vi.fn();
const getPlayback = vi.fn();
vi.mock('$lib/api', () => ({ resolveApiUrl: (p: string) => `http://api${p}` }));
vi.mock('$lib/api_libraryVideo', () => ({
  getVideo: (...a: unknown[]) => getVideo(...a),
  getPlayback: (...a: unknown[]) => getPlayback(...a),
}));
vi.mock('$lib/components/library/video/playbackController.svelte', () => ({
  probeSupport: vi.fn().mockResolvedValue(['original', 'transcode']),
}));
import { clipSources } from './clipSources';

const plan = (over: Partial<PlaybackPlan>): PlaybackPlan => ({
  mode: 'direct',
  state: 'ready',
  media: 'video',
  url: '/v/file',
  mime: null,
  ready_s: null,
  duration_s: null,
  retry_after_s: null,
  can_retry: false,
  note: '',
  ...over,
});

const ctl = () => new AbortController().signal;

describe('clipSources', () => {
  beforeEach(() => {
    getVideo.mockReset().mockResolvedValue({ probe_types: [] });
    getPlayback.mockReset();
  });

  it('offers the prepared HLS version and the plain file, so a failed stream can fall back', async () => {
    getPlayback.mockImplementation(async (_id: string, q: PlaybackQuery) =>
      q.supported.length === 1
        ? plan({ mode: 'transcode', media: 'hls', url: '/v/hls/index.m3u8' })
        : plan({}),
    );
    const found = await clipSources(['v1'], ctl());
    expect(found).toEqual({
      v1: { hls: 'http://api/v/hls/index.m3u8', file: 'http://api/v/file' },
    });
    const asked = getPlayback.mock.calls.map((c) => (c[1] as PlaybackQuery).supported);
    expect(asked).toContainEqual(['transcode']);
    expect(asked).toContainEqual(['original', 'transcode']);
  });

  it('has no HLS version while the copy is not ready, and keeps the plain file', async () => {
    getPlayback.mockImplementation(async (_id: string, q: PlaybackQuery) =>
      q.supported.length === 1
        ? plan({ mode: 'transcode', media: 'hls', state: 'not_started', url: null })
        : plan({}),
    );
    expect(await clipSources(['v1'], ctl())).toEqual({
      v1: { hls: null, file: 'http://api/v/file' },
    });
  });

  it('leaves out a video that has neither, and one whose request failed', async () => {
    getPlayback.mockResolvedValue(
      plan({ mode: 'none', state: 'not_started', url: null }),
    );
    getVideo.mockImplementation(async (id: string) => {
      if (id === 'bad') throw new Error('500');
      return { probe_types: [] };
    });
    expect(await clipSources(['v1', 'bad'], ctl())).toEqual({});
  });
});
