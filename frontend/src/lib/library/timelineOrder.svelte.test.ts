import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('$lib/api_library', async () => {
  const actual =
    await vi.importActual<typeof import('$lib/api_library')>('$lib/api_library');
  return { ...actual, getTimelineBuckets: vi.fn(), getTimelinePhotos: vi.fn() };
});
import { getTimelineBuckets, getTimelinePhotos } from '$lib/api_library';
import { TimelineStore } from '$lib/library/timelineStore.svelte';

const bucket = {
  key: '2024-06',
  label: 'June 2024',
  short_label: 'Jun',
  noun: 'photo',
  count: 1,
  first_taken_local: null,
  last_taken_local: null,
};

async function readMonth(store: TimelineStore): Promise<void> {
  vi.mocked(getTimelineBuckets).mockResolvedValue({
    granularity: 'month',
    buckets: [bucket],
    undated_count: 0,
    total: 1,
    revision: 1,
  });
  vi.mocked(getTimelinePhotos).mockResolvedValue({
    next_cursor: null,
    total: 1,
    total_capped: false,
    total_unknown: false,
    bucket: bucket.key,
    photos: [],
  });
  await store.load();
  store.ensure(bucket.key);
  await vi.waitFor(() => expect(store.sections[bucket.key]?.status).toBe('ready'));
}

afterEach(() => vi.mocked(getTimelinePhotos).mockReset());

describe('the order of a timeline', () => {
  it('asks a month for the served order the store was made with', async () => {
    await readMonth(new TimelineStore(undefined, 'added'));
    expect(vi.mocked(getTimelinePhotos).mock.calls[0]![0]).toMatchObject({
      order: 'added',
    });
  });

  it('leaves the order out when none was chosen, so the server default applies', async () => {
    await readMonth(new TimelineStore());
    expect(vi.mocked(getTimelinePhotos).mock.calls[0]![0]).not.toHaveProperty('order');
  });
});
