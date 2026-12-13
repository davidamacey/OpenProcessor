import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';

const api = vi.hoisted(() => ({ getSharedVideoPlayback: vi.fn() }));
vi.mock('$lib/api_sharing', () => api);

import type { SharedVideoPlayback } from '$contracts/ts/libraryWire';
import SharedVideo from './SharedVideo.svelte';

const URL = '/curation/s/l1/videos/v1/playback';
const q = (id: string) => document.querySelector<HTMLElement>(`[data-testid="${id}"]`);

function answer(over: Partial<SharedVideoPlayback>): SharedVideoPlayback {
  return {
    state: 'ready',
    file_url: '/curation/s/l1/videos/v1/file?copy=c1',
    poster_url: '/curation/s/l1/photos/v1/preview',
    duration_s: 12,
    width: 1920,
    height: 1080,
    mime: 'video/mp4',
    words: null,
    retry_after_s: null,
    ...over,
  };
}

function open(downloadUrl: string | null = null) {
  mountUi(SharedVideo, { playbackUrl: URL, downloadUrl, label: 'Clip' });
}

beforeEach(() => vi.useFakeTimers({ shouldAdvanceTime: true }));
afterEach(() => {
  vi.useRealTimers();
  api.getSharedVideoPlayback.mockReset();
});

describe('SharedVideo', () => {
  it('plays the served file in a plain video element', async () => {
    api.getSharedVideoPlayback.mockResolvedValue(answer({}));
    open();
    await vi.waitFor(() => expect(q('shared-video-player')).not.toBeNull());
    expect(q('shared-video-player')!.getAttribute('src')).toBe(
      '/curation/s/l1/videos/v1/file?copy=c1',
    );
    expect(api.getSharedVideoPlayback).toHaveBeenCalledWith(URL, expect.anything());
  });

  it('shows the served words while preparing and asks again after retry_after_s', async () => {
    api.getSharedVideoPlayback
      .mockResolvedValueOnce(
        answer({
          state: 'preparing',
          file_url: null,
          mime: null,
          words: 'Covering faces and plates.',
          retry_after_s: 3,
        }),
      )
      .mockResolvedValue(answer({}));
    open();
    await vi.waitFor(() =>
      expect(q('shared-video-preparing')!.textContent).toContain(
        'Covering faces and plates.',
      ),
    );
    expect(q('shared-video-player')).toBeNull();
    expect(api.getSharedVideoPlayback).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(2900);
    expect(api.getSharedVideoPlayback).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(200);
    await vi.waitFor(() => expect(q('shared-video-player')).not.toBeNull());
    expect(api.getSharedVideoPlayback).toHaveBeenCalledTimes(2);
  });

  it('shows the served words and no player when it failed', async () => {
    api.getSharedVideoPlayback.mockResolvedValue(
      answer({
        state: 'failed',
        file_url: null,
        mime: null,
        words: 'This video could not be prepared.',
      }),
    );
    open('/curation/s/l1/videos/v1/download');
    await vi.waitFor(() =>
      expect(q('shared-video-failed')!.textContent).toContain(
        'This video could not be prepared.',
      ),
    );
    expect(document.querySelector('video')).toBeNull();
    // Failure never schedules another ask.
    await vi.advanceTimersByTimeAsync(60_000);
    expect(api.getSharedVideoPlayback).toHaveBeenCalledTimes(1);
  });

  it('offers Download only with a served address', async () => {
    api.getSharedVideoPlayback.mockResolvedValue(answer({}));
    open('/curation/s/l1/videos/v1/download');
    await vi.waitFor(() => expect(q('shared-video-download')).not.toBeNull());
    expect(q('shared-video-download')!.getAttribute('href')).toBe(
      '/curation/s/l1/videos/v1/download',
    );
  });

  it('has no Download when the share allows none', async () => {
    api.getSharedVideoPlayback.mockResolvedValue(answer({}));
    open(null);
    await vi.waitFor(() => expect(q('shared-video-player')).not.toBeNull());
    expect(q('shared-video-download')).toBeNull();
  });
});
