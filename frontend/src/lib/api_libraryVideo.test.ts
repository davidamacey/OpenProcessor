import { beforeEach, describe, expect, it, vi } from 'vitest';
import { setScopedPrefix } from '$lib/api';
import {
  getPlayback,
  getTrackVideos,
  getVideo,
  getVideoTrack,
  moveTracks,
  moveVideos,
  postPlayback,
} from '$lib/api_libraryVideo';

const fetchMock = vi.fn();
const json = (body: unknown): Response =>
  new Response(JSON.stringify(body), {
    status: 200,
    headers: { 'content-type': 'application/json' },
  });
const call = (n = 0) => {
  const [url, init] = fetchMock.mock.calls[n] as [string, RequestInit | undefined];
  return { url: new URL(url, 'http://x'), init: init ?? {} };
};

beforeEach(() => {
  fetchMock.mockReset();
  fetchMock.mockImplementation(() => Promise.resolve(json({})));
  vi.stubGlobal('fetch', fetchMock);
  setScopedPrefix('/curation/projects/holiday');
});

describe('video routes', () => {
  it('reads a video, its route and the videos along a track from the library scope', async () => {
    await getVideo('v 1');
    await getVideoTrack('v1');
    await getTrackVideos('t1', { cursor: 'c2' });
    expect(call(0).url.pathname).toBe('/curation/projects/holiday/library/videos/v%201');
    expect(call(1).url.pathname).toBe(
      '/curation/projects/holiday/library/videos/v1/track',
    );
    expect(call(2).url.pathname).toBe(
      '/curation/projects/holiday/library/tracks/t1/videos',
    );
    expect(call(2).url.searchParams.get('cursor')).toBe('c2');
    expect(call(2).url.searchParams.get('limit')).toBe('100');
  });

  it('asks for a plan with one query key per answered probe, and writes nothing', async () => {
    await getPlayback('v1', { supported: ['original', 'remux'], failed: ['original'] });
    const { url, init } = call();
    expect(url.pathname).toBe('/curation/projects/holiday/library/videos/v1/playback');
    expect(url.searchParams.getAll('supported')).toEqual(['original', 'remux']);
    expect(url.searchParams.getAll('failed')).toEqual(['original']);
    expect(init.method ?? 'GET').toBe('GET');
  });

  it('omits failed when nothing failed, and posts the mode as JSON', async () => {
    await getPlayback('v1', { supported: ['original'], failed: [] });
    expect(call(0).url.searchParams.has('failed')).toBe(false);
    await postPlayback('v1', { mode: 'remux' });
    const { url, init } = call(1);
    expect(url.pathname).toBe('/curation/projects/holiday/library/videos/v1/playback');
    expect(init.method).toBe('POST');
    expect(init.body).toBe(JSON.stringify({ mode: 'remux' }));
    expect(new Headers(init.headers).get('content-type')).toBe('application/json');
  });
});

describe('trash routes', () => {
  it('moves videos and tracks in and out of the trash, one POST each', async () => {
    await moveVideos(['v1', 'v2'], true);
    await moveVideos(['v1'], false);
    await moveTracks(['t1'], true);
    await moveTracks(['t1'], false);
    const paths = [0, 1, 2, 3].map((n) => call(n).url.pathname);
    expect(paths).toEqual([
      '/curation/projects/holiday/library/videos/trash',
      '/curation/projects/holiday/library/videos/restore',
      '/curation/projects/holiday/library/tracks/trash',
      '/curation/projects/holiday/library/tracks/restore',
    ]);
    expect(call(0).init.method).toBe('POST');
    expect(JSON.parse(String(call(0).init.body))).toEqual({
      ids: ['v1', 'v2'],
      dry_run: false,
    });
  });
});
