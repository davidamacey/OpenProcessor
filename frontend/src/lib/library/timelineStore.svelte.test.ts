import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('$lib/api_library', async () => {
  const actual =
    await vi.importActual<typeof import('$lib/api_library')>('$lib/api_library');
  return { ...actual, getTimelineBuckets: vi.fn(), getTimelinePhotos: vi.fn() };
});
import { getTimelineBuckets, getTimelinePhotos } from '$lib/api_library';
import { TimelineStore } from '$lib/library/timelineStore.svelte';
import { momentTile } from '$lib/test/fixtures/libraryWire';

const tile = (id: string) => momentTile(id);
const bucket = (key: string, count: number) => ({
  key,
  label: key,
  short_label: key,
  noun: 'photo',
  count,
  first_taken_local: null,
  last_taken_local: null,
});
const page = (ids: string[], next: string | null) => ({
  next_cursor: next,
  total: ids.length,
  total_capped: false,
  total_unknown: false,
  bucket: 'b',
  photos: ids.map(tile),
});

afterEach(() => vi.mocked(getTimelinePhotos).mockReset());

async function loaded(): Promise<TimelineStore> {
  vi.mocked(getTimelineBuckets).mockResolvedValue({
    granularity: 'month',
    buckets: [bucket('2024-05', 3), bucket('2024-04', 1)],
    undated_count: 0,
    total: 4,
    revision: 1,
  });
  const store = new TimelineStore();
  await store.load();
  return store;
}

describe('TimelineStore', () => {
  it('shows the exact total, or the cap once a month page was served capped', async () => {
    const store = await loaded();
    expect(store.shownTotal).toEqual({ total: 4, capped: false });
    vi.mocked(getTimelinePhotos).mockResolvedValueOnce({
      ...page(['a'], null),
      total: 10000,
      total_capped: true,
    });
    store.ensure('2024-05');
    await vi.waitFor(() => expect(store.sections['2024-05']?.status).toBe('ready'));
    expect(store.shownTotal).toEqual({ total: 10000, capped: true });
  });

  it('reads the month counts first and no photos', async () => {
    const store = await loaded();
    expect(store.status).toBe('ready');
    expect(store.buckets.map((b) => b.key)).toEqual(['2024-05', '2024-04']);
    expect(getTimelinePhotos).not.toHaveBeenCalled();
  });

  it('reads every page of a month once, in the served order', async () => {
    const store = await loaded();
    vi.mocked(getTimelinePhotos)
      .mockResolvedValueOnce(page(['a', 'b'], 'c1'))
      .mockResolvedValueOnce(page(['c'], null));
    store.ensure('2024-05');
    store.ensure('2024-05');
    await vi.waitFor(() => expect(store.sections['2024-05']?.status).toBe('ready'));
    expect(getTimelinePhotos).toHaveBeenCalledTimes(2);
    expect(vi.mocked(getTimelinePhotos).mock.calls[1]![0]).toMatchObject({
      bucket: '2024-05',
      cursor: 'c1',
    });
    expect(store.loadedIds()).toEqual(['a', 'b', 'c']);
  });

  it('marks a month failed and reads it again on retry', async () => {
    const store = await loaded();
    vi.mocked(getTimelinePhotos).mockRejectedValueOnce(new Error('down'));
    store.ensure('2024-04');
    await vi.waitFor(() => expect(store.sections['2024-04']?.status).toBe('failed'));
    vi.mocked(getTimelinePhotos).mockResolvedValueOnce(page(['d'], null));
    store.retry('2024-04');
    await vi.waitFor(() => expect(store.sections['2024-04']?.status).toBe('ready'));
    expect(store.loadedIds()).toEqual(['d']);
  });

  it('shows the failure when the month counts do not load', async () => {
    vi.mocked(getTimelineBuckets).mockRejectedValueOnce(new Error('down'));
    const store = new TimelineStore();
    await store.load();
    expect(store.status).toBe('failed');
    expect(store.error).toBeInstanceOf(Error);
  });

  it('re-reads the counts and the loaded months after a write, keeping them on screen', async () => {
    const store = await loaded();
    vi.mocked(getTimelinePhotos).mockResolvedValueOnce(page(['a', 'b'], null));
    store.ensure('2024-05');
    await vi.waitFor(() => expect(store.sections['2024-05']?.status).toBe('ready'));
    let answer: (v: ReturnType<typeof page>) => void = () => {};
    vi.mocked(getTimelinePhotos).mockReturnValueOnce(new Promise((r) => (answer = r)));
    const done = store.refresh();
    await vi.waitFor(() => expect(getTimelinePhotos).toHaveBeenCalledTimes(2));
    expect(store.photosOf('2024-05')).toEqual(['a', 'b']);
    expect(store.photosOf('2024-04')).toBeNull();
    answer(page(['b'], null));
    await done;
    expect(store.photosOf('2024-05')).toEqual(['b']);
  });

  it('shows another filter from its own month counts', async () => {
    const store = await loaded();
    vi.mocked(getTimelinePhotos).mockResolvedValueOnce(page(['a'], null));
    store.ensure('2024-05');
    await vi.waitFor(() => expect(store.sections['2024-05']?.status).toBe('ready'));
    await store.show({ ...store.filter, class_name: ['widget'] });
    expect(vi.mocked(getTimelineBuckets).mock.lastCall![0]).toMatchObject({
      class_name: ['widget'],
    });
    expect(store.sections).toEqual({});
    store.ensure('2024-05');
    expect(vi.mocked(getTimelinePhotos).mock.lastCall![0]).toMatchObject({
      class_name: ['widget'],
    });
  });
});

describe('TimelineStore zoom', () => {
  it('asks for the buckets of the zoom level and starts again when it changes', async () => {
    vi.mocked(getTimelineBuckets).mockReset();
    vi.mocked(getTimelineBuckets).mockResolvedValue({
      granularity: 'day',
      buckets: [bucket('2024-05-30', 2)],
      undated_count: 0,
      total: 2,
      revision: 1,
    });
    const store = new TimelineStore();
    await store.show(store.filter, 'day');
    expect(vi.mocked(getTimelineBuckets).mock.calls[0]![0]).toMatchObject({
      granularity: 'day',
    });
    expect(store.buckets.map((b) => b.key)).toEqual(['2024-05-30']);
    await store.show(store.filter, 'year');
    expect(vi.mocked(getTimelineBuckets).mock.calls[1]![0]).toMatchObject({
      granularity: 'year',
    });
    await store.refresh();
    expect(vi.mocked(getTimelineBuckets).mock.calls[2]![0]).toMatchObject({
      granularity: 'year',
    });
  });
});
