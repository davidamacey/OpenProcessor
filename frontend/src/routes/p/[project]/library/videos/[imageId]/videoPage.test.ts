/**
 * The video page's back link names the page the person came from: the video's own track when
 * the server serves one, otherwise the Videos list. It is never the track list's "All tracks".
 */
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';

vi.mock('$app/state', () => ({
  page: { params: { project: 'default', imageId: 'v1' } },
}));
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));
vi.mock('$app/navigation', () => ({ goto: vi.fn() }));
vi.mock('$lib/api_libraryVideo', () => ({ getVideo: vi.fn() }));
vi.mock('$components/library/video/VideoOnMap.svelte', () => ({ default: () => {} }));

import { getVideo } from '$lib/api_libraryVideo';
import Page from './+page.svelte';

const video = (track_id: string | null) => ({
  video_id: 'v1',
  file_name: 'clip.mov',
  track_id,
  has_track: track_id !== null,
  codec_label: null,
});
const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};

beforeEach(() => {
  document.body.innerHTML = '';
});

describe('video page back link', () => {
  it('goes to the video\'s own track, named "Track"', async () => {
    vi.mocked(getVideo).mockResolvedValue(video('t9') as never);
    const el = mountUi(Page);
    await settle();
    const back = el.querySelector<HTMLAnchorElement>('[data-testid="page-back"]')!;
    expect(back.textContent).toContain('Track');
    expect(back.textContent).not.toContain('All tracks');
    expect(back.getAttribute('href')).toBe('/p/default/library/tracks/t9');
  });

  it('goes to the Videos list when the video has no track', async () => {
    vi.mocked(getVideo).mockResolvedValue(video(null) as never);
    const el = mountUi(Page);
    await settle();
    const back = el.querySelector<HTMLAnchorElement>('[data-testid="page-back"]')!;
    expect(back.textContent).toContain('Videos');
    expect(back.getAttribute('href')).toBe('/p/default/library/videos');
  });
});
