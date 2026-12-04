import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { setScopedPrefix } from '$lib/api';
import { mountUi } from '$lib/test/mountUi';
import StatisticsPage from './StatisticsPage.svelte';
import UploadHeatmap from './UploadHeatmap.svelte';

const getStatistics = vi.fn();
const refreshStatistics = vi.fn();
vi.mock('$lib/api_libraryRunning', () => ({
  getStatistics: (...a: unknown[]) => getStatistics(...a),
  refreshStatistics: (...a: unknown[]) => refreshStatistics(...a),
}));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const stats = (over: Record<string, unknown> = {}) => ({
  computed_at: '2026-11-27T03:00:00Z',
  n_photos: 48000,
  n_videos: 310,
  n_live_photos: 900,
  n_raw_pairs: 1200,
  bytes_uploaded: 120_000_000_000,
  bytes_on_folders: 410_000_000_000,
  bytes_videos: 88_000_000_000,
  photos_by_year: { '2018': 9000, '2019': 12000 },
  days: [
    { day: '2026-11-27', photos: 42 },
    { day: '2026-11-20', photos: 5 },
  ],
  sentence: 'Computed last night.',
  ...over,
});

beforeEach(() => {
  vi.clearAllMocks();
  setScopedPrefix('/curation/projects/p');
});

describe('StatisticsPage', () => {
  it('shows the figures, the served sentence and the time it was computed', async () => {
    getStatistics.mockResolvedValue(stats());
    const el = mountUi(StatisticsPage);
    await settle();
    expect(el.textContent).toContain('48,000');
    expect(el.textContent).not.toContain('Computed last night.');
    expect(el.querySelector('[data-testid="heatmap-legend"]')).not.toBeNull();
    expect(el.querySelector('[data-testid="stats-as-of"]')).not.toBeNull();
    expect(el.querySelectorAll('[data-testid="year-row"]').length).toBe(2);
  });

  it('says it is not computed yet before the first snapshot', async () => {
    getStatistics.mockResolvedValue(
      stats({
        computed_at: null,
        n_photos: 0,
        days: [],
        photos_by_year: {},
        sentence: 'Count your library to see its figures.',
      }),
    );
    const el = mountUi(StatisticsPage);
    await settle();
    expect(el.querySelector('[data-testid="empty-state"]')).not.toBeNull();
    // Said once, in the empty state: the page header does not say it again.
    expect(el.textContent!.split('Count your library to see its figures.')).toHaveLength(
      2,
    );
  });

  it('refreshes once while the refresh is on its way', async () => {
    getStatistics.mockResolvedValue(stats());
    let release: (v: unknown) => void = () => {};
    refreshStatistics.mockReturnValue(new Promise((r) => (release = r)));
    const el = mountUi(StatisticsPage);
    await settle();
    const btn = el.querySelector<HTMLButtonElement>('[data-testid="stats-refresh"]')!;
    btn.click();
    btn.click();
    flushSync();
    expect(refreshStatistics).toHaveBeenCalledTimes(1);
    release({
      id: 'j',
      label: 'Statistics',
      kind: 'k',
      kind_label: 'k',
      started_at: null,
    });
    await settle();
  });
});

describe('UploadHeatmap', () => {
  it('draws one cell per served day with its count in the tooltip', () => {
    const el = mountUi(UploadHeatmap, {
      days: [{ day: '2026-11-27', photos: 42 }],
      endDay: '2026-11-27',
    });
    const cell = el.querySelector('[data-day="2026-11-27"]')!;
    expect(cell.querySelector('title')!.textContent).toContain('42');
    expect(el.querySelector('svg')!.getAttribute('role')).toBe('img');
  });
});
