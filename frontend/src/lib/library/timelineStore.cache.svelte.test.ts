import { beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('$lib/api_library', async () => {
  const actual =
    await vi.importActual<typeof import('$lib/api_library')>('$lib/api_library');
  return { ...actual, getTimelineBuckets: vi.fn(), getTimelinePhotos: vi.fn() };
});
import { getTimelineBuckets, getTimelinePhotos } from '$lib/api_library';
import { listCache } from '$lib/listCache';
import {
  NO_FILTER,
  TimelineStore,
  timelineCache,
} from '$lib/library/timelineStore.svelte';
import { momentTile } from '$lib/test/fixtures/libraryWire';

const bucket = (key: string, count: number) => ({
  key,
  label: key,
  short_label: key,
  noun: 'photo',
  count,
  first_taken_local: null,
  last_taken_local: null,
});
const buckets = (...b: ReturnType<typeof bucket>[]) => ({
  granularity: 'month' as const,
  buckets: b,
  undated_count: 0,
  total: b.reduce((n, x) => n + x.count, 0),
  revision: 1,
});
const monthPage = (ids: string[]) => ({
  next_cursor: null,
  total: ids.length,
  total_capped: false,
  total_unknown: false,
  bucket: 'b',
  photos: ids.map((id) => momentTile(id)),
});

/** A visit that read the two months and left. */
async function visit(scrollTop: number): Promise<void> {
  vi.mocked(getTimelineBuckets).mockResolvedValue(
    buckets(bucket('2024-05', 2), bucket('2024-04', 1)),
  );
  vi.mocked(getTimelinePhotos).mockImplementation(async (q) =>
    monthPage(q.bucket === '2024-05' ? ['a', 'b'] : ['c']),
  );
  const store = new TimelineStore();
  await store.show(NO_FILTER, 'month', { restore: true });
  store.ensure('2024-05');
  store.ensure('2024-04');
  await vi.waitFor(() => expect(store.loadedIds()).toHaveLength(3));
  store.remember(scrollTop);
  store.dispose();
}

beforeEach(() => {
  timelineCache.clear();
  listCache.clear();
  vi.mocked(getTimelineBuckets).mockReset();
  vi.mocked(getTimelinePhotos).mockReset();
});

describe('TimelineStore cache', () => {
  it('opens at once on the months and photos of the last visit, and reads the counts again', async () => {
    await visit(900);
    vi.mocked(getTimelinePhotos).mockClear();
    let answer!: (v: ReturnType<typeof buckets>) => void;
    vi.mocked(getTimelineBuckets).mockReturnValue(new Promise((r) => (answer = r)));

    const store = new TimelineStore();
    const reading = store.show(NO_FILTER, 'month', { restore: true });
    expect(store.status).toBe('ready');
    expect(store.loadedIds()).toEqual(['a', 'b', 'c']);
    expect(store.restoredScroll).toBe(900);

    answer(buckets(bucket('2024-05', 2), bucket('2024-04', 1)));
    await reading;
    // Nothing changed in the counts: the photos stay on screen, and a month is read again, in
    // place, only when the grid asks for it (it nears the screen).
    expect(store.loadedIds()).toEqual(['a', 'b', 'c']);
    expect(getTimelinePhotos).not.toHaveBeenCalled();
    vi.mocked(getTimelinePhotos).mockResolvedValueOnce(monthPage(['a2', 'b']));
    store.ensure('2024-05');
    expect(store.sections['2024-05']?.status).toBe('ready');
    await vi.waitFor(() => expect(store.photosOf('2024-05')).toEqual(['a2', 'b']));
    store.ensure('2024-05');
    expect(getTimelinePhotos).toHaveBeenCalledTimes(1);
    expect(store.photosOf('2024-04')).toEqual(['c']);
  });

  it('drops the photos of a month whose count changed, and keeps the rest', async () => {
    await visit(900);
    vi.mocked(getTimelineBuckets).mockResolvedValue(
      buckets(bucket('2024-06', 1), bucket('2024-05', 3), bucket('2024-04', 1)),
    );
    const store = new TimelineStore();
    await store.show(NO_FILTER, 'month', { restore: true });
    expect(store.buckets.map((b) => b.key)).toEqual(['2024-06', '2024-05', '2024-04']);
    expect(store.sections['2024-05']).toBeUndefined();
    expect(store.photosOf('2024-04')).toEqual(['c']);
  });

  it('starts empty and loading for a plain show (a refresh), and for another filter', async () => {
    await visit(900);
    vi.mocked(getTimelineBuckets).mockReturnValue(new Promise(() => {}));
    const plain = new TimelineStore();
    void plain.show(NO_FILTER, 'month');
    expect(plain.status).toBe('loading');
    const other = new TimelineStore();
    void other.show({ ...NO_FILTER, favourite: true }, 'month', { restore: true });
    expect(other.status).toBe('loading');
    expect(other.loadedIds()).toEqual([]);
  });

  it('keeps the cached screen when the counts cannot be read, and forgets it', async () => {
    await visit(900);
    vi.mocked(getTimelineBuckets).mockRejectedValue(new Error('down'));
    const store = new TimelineStore();
    await store.show(NO_FILTER, 'month', { restore: true });
    expect(store.status).toBe('ready');
    expect(store.loadedIds()).toEqual(['a', 'b', 'c']);
    expect(timelineCache.size).toBe(0);
  });

  it('is emptied by a project change like the other lists', async () => {
    await visit(10);
    expect(timelineCache.size).toBe(1);
    const { resetForProjectChange } = await import('$lib/projectChange');
    resetForProjectChange();
    expect(timelineCache.size).toBe(0);
  });
});
