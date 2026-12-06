/** The moments panel: loading, failed with retry, the served moments that seek, and the served note. */
import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { VideoMoments } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import VideoMomentsPanel from './VideoMomentsPanel.svelte';

const api = vi.hoisted(() => ({ getVideoMoments: vi.fn() }));
vi.mock('$lib/api_libraryVideo', () => api);

const moments = (over: Partial<VideoMoments> = {}): VideoMoments => ({
  image_id: 'i1',
  q: 'beach',
  note: '',
  moments: [
    {
      t_s: 41,
      time_words: '0:41',
      start_s: 40,
      end_s: 42,
      why: 'picture',
      why_words: 'What is in the picture matches.',
      frame: {
        sheet_url: '/curation/projects/p/library/videos/i1/storyboard/0.jpg',
        x: 160,
        y: 0,
        w: 160,
        h: 90,
        sheet_w: 1600,
        sheet_h: 900,
      },
    },
    {
      t_s: 95,
      time_words: '1:35',
      start_s: 94,
      end_s: 97,
      why: 'caption',
      why_words: 'Words in the captions match.',
      frame: {
        sheet_url: '/curation/projects/p/library/videos/i1/storyboard/0.jpg',
        x: 320,
        y: 0,
        w: 160,
        h: 90,
        sheet_w: 1600,
        sheet_h: 900,
      },
    },
  ],
  ...over,
});
const rows = (el: HTMLElement) => [
  ...el.querySelectorAll<HTMLElement>('[data-testid="video-moment"]'),
];

beforeEach(() => api.getVideoMoments.mockReset());

describe('VideoMomentsPanel', () => {
  it('asks for the words of the search and lists each served moment with its reason', async () => {
    api.getVideoMoments.mockResolvedValue(moments());
    const el = mountUi(VideoMomentsPanel, { imageId: 'i1', q: 'beach', onseek: vi.fn() });
    expect(el.querySelector('[data-testid="video-moments-loading"]')).not.toBeNull();
    await vi.waitFor(() => expect(rows(el).length).toBe(2));
    expect(api.getVideoMoments.mock.calls[0]!.slice(0, 2)).toEqual(['i1', 'beach']);
    expect(rows(el)[0]!.textContent).toContain('0:41');
    expect(rows(el)[0]!.textContent).toContain('What is in the picture matches.');
    expect(rows(el)[1]!.textContent).toContain('Words in the captions match.');
  });

  it('shows the served still of each moment beside its time', async () => {
    api.getVideoMoments.mockResolvedValue(moments());
    const el = mountUi(VideoMomentsPanel, { imageId: 'i1', q: 'beach', onseek: vi.fn() });
    await vi.waitFor(() =>
      expect(el.querySelectorAll('[data-testid="video-moment"]').length).toBe(2),
    );
    const stills = [...el.querySelectorAll('[data-testid="frame-tile"] > span')];
    expect(stills.map((i) => i.getAttribute('style'))).toEqual([
      expect.stringContaining('/videos/i1/storyboard/0.jpg'),
      expect.stringContaining('/videos/i1/storyboard/0.jpg'),
    ]);
  });

  it('moves the player to the pressed moment and hands over the best one', async () => {
    api.getVideoMoments.mockResolvedValue(moments());
    const onseek = vi.fn();
    const onfirst = vi.fn();
    const el = mountUi(VideoMomentsPanel, { imageId: 'i1', q: 'beach', onseek, onfirst });
    await vi.waitFor(() => expect(rows(el).length).toBe(2));
    expect(onfirst).toHaveBeenCalledWith(41);
    rows(el)[1]!.click();
    expect(onseek).toHaveBeenCalledWith(95);
  });

  it('says the served note when the video has no moment, and hands over none', async () => {
    api.getVideoMoments.mockResolvedValue(
      moments({ moments: [], note: 'Nothing in this video matches.' }),
    );
    const onfirst = vi.fn();
    const el = mountUi(VideoMomentsPanel, {
      imageId: 'i1',
      q: 'beach',
      onseek: vi.fn(),
      onfirst,
    });
    await vi.waitFor(() =>
      expect(
        el.querySelector('[data-testid="video-moments-note"]')!.textContent,
      ).toContain('Nothing in this video matches.'),
    );
    expect(onfirst).toHaveBeenCalledWith(null);
  });

  it('shows the failure with a retry that reads again', async () => {
    api.getVideoMoments.mockRejectedValueOnce(new Error('boom'));
    const el = mountUi(VideoMomentsPanel, { imageId: 'i1', q: 'beach', onseek: vi.fn() });
    await vi.waitFor(() => expect(el.textContent).toContain('The moments did not load'));
    api.getVideoMoments.mockResolvedValue(moments());
    const retry = [...el.querySelectorAll('button')].find((b) =>
      /try again|retry/i.test(b.textContent ?? ''),
    );
    expect(retry).toBeDefined();
    retry!.click();
    await vi.waitFor(() => expect(rows(el).length).toBe(2));
  });
});
