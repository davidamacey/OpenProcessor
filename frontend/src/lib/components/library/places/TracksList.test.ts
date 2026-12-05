import { tick } from 'svelte';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { laidOut } from '$lib/test/layout';
import { mountUi } from '$lib/test/mountUi';
import TracksList from './TracksList.svelte';

const getTracks = vi.hoisted(() => vi.fn());
vi.mock('$lib/api_libraryPlaces', () => ({ getTracks }));

const track = {
  track_id: 't-1',
  title: 'Track from a video of June 14, 2019',
  source_kind: 'video',
  source_label: 'Video',
  device: null,
  file_name: 'GX010042.MP4',
  start_utc: '2019-06-14T10:00:00Z',
  end_utc: '2019-06-14T10:30:00Z',
  n_points: 12,
  bbox: [0, 0, 1, 1],
  image_id: 'v-1',
};

laidOut();

describe('TracksList', () => {
  beforeEach(() => {
    getTracks.mockResolvedValue({
      tracks: [track],
      total: 1,
      total_capped: false,
      total_unknown: false,
      next_cursor: null,
    });
  });

  it('cuts a long title with an ellipsis and a tooltip that carries the whole title', async () => {
    const el = mountUi(TracksList, {});
    for (let i = 0; i < 20 && !el.querySelector('[data-testid=track-card]'); i++) {
      await tick();
      await Promise.resolve();
    }
    const title = el.querySelector('[data-testid=track-card] .truncate') as HTMLElement;
    expect(title.textContent?.trim()).toBe(track.title);
    expect(title.getAttribute('title')).toContain(track.title);
  });

  it('names the file on the card so two tracks of one day can be told apart, and the clock', async () => {
    const el = mountUi(TracksList, {});
    for (let i = 0; i < 20 && !el.querySelector('[data-testid=track-card]'); i++) {
      await tick();
      await Promise.resolve();
    }
    const text = el.querySelector('[data-testid=track-card]')!.textContent ?? '';
    expect(text).toContain('GX010042.MP4');
    expect(text).toContain('UTC');
  });
});
