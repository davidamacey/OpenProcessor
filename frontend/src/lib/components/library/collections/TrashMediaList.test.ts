import { describe, expect, it, vi } from 'vitest';
import type { TrashTrackTile } from '$contracts/ts/libraryWire';
import { laidOut, settle } from '$lib/test/layout';
import { mountUi } from '$lib/test/mountUi';
import TrashMediaList from './TrashMediaList.svelte';

const track: TrashTrackTile = {
  track_id: 't1',
  file_name: 'walk.gpx',
  start_utc: null,
  n_points: 5,
  trashed_at: '2026-11-01T10:00:00+00:00',
  days_left: 12,
};

laidOut();

describe('TrashMediaList', () => {
  it('shows a track by its points, marks the selected row and selects on a click', async () => {
    const ontoggle = vi.fn();
    const el = mountUi(TrashMediaList, {
      rows: [track],
      selected: new Set(['t1']),
      ontoggle,
      total: 1,
      capped: false,
      unknown: false,
      busy: false,
    });
    await settle();
    const row = el.querySelector('[data-testid="trash-media-row"]')!;
    expect(row.getAttribute('aria-pressed')).toBe('true');
    expect(row.textContent).toContain('No recorded time, 5 points');
    expect(el.querySelector('[data-testid="days-left"]')!.textContent).toBe(
      '12 days left',
    );
    (row as HTMLElement).click();
    expect(ontoggle).toHaveBeenCalledWith('t1');
  });

  it('lets the time and the length or point count wrap instead of cutting them', async () => {
    const el = mountUi(TrashMediaList, {
      kind: 'track',
      rows: [track],
      selected: new Set<string>(),
      ontoggle: () => undefined,
      total: 1,
      capped: false,
      unknown: false,
      busy: false,
    });
    await settle();
    const meta = [
      ...el.querySelectorAll('[data-testid="trash-media-row"] span.block'),
    ].find((s) => s.textContent?.includes('5 points'))!;
    expect(meta.className).not.toContain('truncate');
    expect(meta.className).toContain('break-words');
  });
});
