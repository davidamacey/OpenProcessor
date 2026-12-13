/**
 * A timeline follows the library: a `library.changed` frame (announced through the one shared bus)
 * reads the counts and the shown months again, keeping what is on screen until the new pages arrive.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('$lib/api_library', async () => {
  const actual =
    await vi.importActual<typeof import('$lib/api_library')>('$lib/api_library');
  return { ...actual, getTimelineBuckets: vi.fn(), getTimelinePhotos: vi.fn() };
});
import { getTimelineBuckets, getTimelinePhotos } from '$lib/api_library';
import { announceLibraryChanged } from '$lib/library/libraryChanges';
import { TimelineStore } from '$lib/library/timelineStore.svelte';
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
const buckets = (count: number) => ({
  granularity: 'month' as const,
  buckets: [bucket('2024-05', count)],
  undated_count: 0,
  total: count,
  revision: count,
});
const month = (ids: string[]) => ({
  next_cursor: null,
  total: ids.length,
  total_capped: false,
  total_unknown: false,
  bucket: '2024-05',
  photos: ids.map((id) => momentTile(id)),
});

beforeEach(() => vi.useFakeTimers());
afterEach(() => {
  vi.useRealTimers();
  vi.mocked(getTimelineBuckets).mockReset();
  vi.mocked(getTimelinePhotos).mockReset();
});

describe('TimelineStore live updates', () => {
  it('reads the counts and the shown months again when the library changes', async () => {
    vi.mocked(getTimelineBuckets).mockResolvedValueOnce(buckets(1));
    vi.mocked(getTimelinePhotos).mockResolvedValueOnce(month(['a']));
    const store = new TimelineStore();
    await store.load();
    store.ensure('2024-05');
    await vi.waitFor(() => expect(store.sections['2024-05']?.status).toBe('ready'));

    vi.mocked(getTimelineBuckets).mockResolvedValueOnce(buckets(2));
    vi.mocked(getTimelinePhotos).mockResolvedValueOnce(month(['b', 'a']));
    announceLibraryChanged();
    await vi.advanceTimersByTimeAsync(5_000);

    expect(store.total).toBe(2);
    expect(store.photosOf('2024-05')).toEqual(['b', 'a']);
    store.dispose();
  });

  it('answers a burst of frames with one read', async () => {
    vi.mocked(getTimelineBuckets).mockResolvedValueOnce(buckets(1));
    const store = new TimelineStore();
    await store.load();
    vi.mocked(getTimelineBuckets).mockClear().mockResolvedValue(buckets(2));
    for (let i = 0; i < 6; i++) announceLibraryChanged();
    await vi.advanceTimersByTimeAsync(5_000);
    expect(getTimelineBuckets).toHaveBeenCalledTimes(1);
    store.dispose();
  });

  it('keeps the photos on screen while the new pages are read', async () => {
    vi.mocked(getTimelineBuckets).mockResolvedValueOnce(buckets(1));
    vi.mocked(getTimelinePhotos).mockResolvedValueOnce(month(['a']));
    const store = new TimelineStore();
    await store.load();
    store.ensure('2024-05');
    await vi.waitFor(() => expect(store.sections['2024-05']?.status).toBe('ready'));

    vi.mocked(getTimelineBuckets).mockResolvedValueOnce(buckets(2));
    vi.mocked(getTimelinePhotos).mockReturnValueOnce(new Promise(() => {}));
    announceLibraryChanged();
    await vi.advanceTimersByTimeAsync(5_000);

    expect(store.sections['2024-05']?.status).toBe('ready');
    expect(store.photosOf('2024-05')).toEqual(['a']);
    store.dispose();
  });

  it('tries again when the first read had failed', async () => {
    vi.mocked(getTimelineBuckets).mockRejectedValueOnce(new Error('down'));
    const store = new TimelineStore();
    await store.load();
    expect(store.status).toBe('failed');
    vi.mocked(getTimelineBuckets).mockResolvedValueOnce(buckets(3));
    announceLibraryChanged();
    await vi.advanceTimersByTimeAsync(5_000);
    expect(store.status).toBe('ready');
    expect(store.total).toBe(3);
    store.dispose();
  });

  it('stops listening when disposed', async () => {
    vi.mocked(getTimelineBuckets).mockResolvedValueOnce(buckets(1));
    const store = new TimelineStore();
    await store.load();
    store.dispose();
    vi.mocked(getTimelineBuckets).mockClear();
    announceLibraryChanged();
    await vi.advanceTimersByTimeAsync(5_000);
    expect(getTimelineBuckets).not.toHaveBeenCalled();
  });
});
