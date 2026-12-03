import { describe, expect, it, vi } from 'vitest';
import type { TrashTrackTile, TrashVideoTile } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import TrashMediaList from './TrashMediaList.svelte';

const video: TrashVideoTile = {
  video_id: 'v1',
  file_name: 'clip.mov',
  start_utc: '2019-06-14T17:20:00+00:00',
  duration_s: 75,
  trashed_at: '2026-11-01T10:00:00+00:00',
  days_left: 1,
};
const track: TrashTrackTile = {
  track_id: 't1',
  file_name: 'walk.gpx',
  start_utc: null,
  n_points: 5,
  trashed_at: '2026-11-01T10:00:00+00:00',
  days_left: 12,
};

describe('TrashMediaList', () => {
  it('shows each video with its length and the days it has left, and selects on a click', () => {
    const ontoggle = vi.fn();
    const el = mountUi(TrashMediaList, {
      kind: 'video',
      rows: [video],
      selected: new Set<string>(),
      ontoggle,
    });
    const row = el.querySelector<HTMLElement>('[data-testid="trash-media-row"]')!;
    expect(row.textContent).toContain('clip.mov');
    expect(row.textContent).toContain('1m 15s');
    expect(el.querySelector('[data-testid="days-left"]')!.textContent).toBe('1 day left');
    row.click();
    expect(ontoggle).toHaveBeenCalledWith('v1');
  });

  it('shows a track by its points and marks the selected row', () => {
    const el = mountUi(TrashMediaList, {
      kind: 'track',
      rows: [track],
      selected: new Set(['t1']),
      ontoggle: () => undefined,
    });
    const row = el.querySelector('[data-testid="trash-media-row"]')!;
    expect(row.getAttribute('aria-pressed')).toBe('true');
    expect(row.textContent).toContain('No recorded time, 5 points');
    expect(el.querySelector('[data-testid="days-left"]')!.textContent).toBe(
      '12 days left',
    );
  });

  it('lets the time and the length or point count wrap instead of cutting them', () => {
    const el = mountUi(TrashMediaList, {
      kind: 'track',
      rows: [track],
      selected: new Set<string>(),
      ontoggle: () => undefined,
    });
    const meta = [
      ...el.querySelectorAll('[data-testid="trash-media-row"] span.block'),
    ].find((s) => s.textContent?.includes('5 points'))!;
    expect(meta.className).not.toContain('truncate');
    expect(meta.className).toContain('break-words');
  });
});
