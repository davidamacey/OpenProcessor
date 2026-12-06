import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import { mountUi, snip } from '$lib/test/mountUi';
import { NO_FILTER, timelineCache } from '$lib/library/timelineStore.svelte';
import * as api from '$lib/api_library';
import { ApiError } from '$lib/api_errors';
import LibraryPhotoList from './LibraryPhotoList.svelte';

vi.mock('$app/navigation', () => ({
  goto: vi.fn(),
  afterNavigate: vi.fn(),
  beforeNavigate: vi.fn(),
}));
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));
vi.mock('$lib/api_library', async () => {
  const actual =
    await vi.importActual<typeof import('$lib/api_library')>('$lib/api_library');
  return {
    ...actual,
    getTimelineBuckets: vi.fn().mockResolvedValue({
      granularity: 'month',
      buckets: [
        {
          key: '2024-05',
          label: 'May 2024',
          short_label: 'May',
          noun: 'photo',
          count: 3,
          first_taken_local: null,
          last_taken_local: null,
        },
      ],
      undated_count: 0,
      total: 3,
      revision: 1,
    }),
    getTimelinePhotos: vi.fn().mockResolvedValue({
      next_cursor: null,
      total: 3,
      total_capped: false,
      total_unknown: false,
      bucket: '2024-05',
      photos: [],
    }),
  };
});

const HELP = 'Grouped by the month each photo was taken.';
const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};

function stubLayout(narrow: boolean) {
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe() {}
      unobserve() {}
      disconnect() {}
    },
  );
  vi.stubGlobal('matchMedia', () => ({
    matches: narrow,
    addEventListener: () => {},
    removeEventListener: () => {},
  }));
}

function mountList(narrow: boolean, noun?: string) {
  stubLayout(narrow);
  return mountUi(LibraryPhotoList, {
    title: 'Recently added',
    help: HELP,
    filter: NO_FILTER,
    failedTitle: 'Recently added did not load',
    noun,
    empty: snip('<p>Nothing</p>'),
  });
}

beforeEach(() => {
  document.body.innerHTML = '';
  timelineCache.clear();
});
afterEach(() => vi.unstubAllGlobals());

describe('LibraryPhotoList help line', () => {
  it('on a phone the help is behind an info button instead of dropped', async () => {
    const el = mountList(true);
    await settle();
    expect(el.querySelector('header p')!.textContent).not.toContain(HELP);
    const open = el.querySelector<HTMLButtonElement>('[data-testid="list-help-open"]')!;
    expect(open.getAttribute('aria-label')).toBe('About this list');
    open.click();
    flushSync();
    expect(el.querySelector('[data-testid="list-help"]')!.textContent).toBe(HELP);
  });

  it('on a wide screen the help stays under the title and there is no button', async () => {
    const el = mountList(false);
    await settle();
    expect(el.querySelector('header p')!.textContent).toContain(HELP);
    expect(el.querySelector('[data-testid="list-help-open"]')).toBeNull();
  });
});

describe('LibraryPhotoList count', () => {
  it("counts photos by default and the list's own noun when it has one", async () => {
    const photos = mountList(false);
    await settle();
    expect(photos.querySelector('header p')!.textContent).toContain('3 photos');
    const videos = mountList(false, 'video');
    await settle();
    expect(videos.querySelector('header p')!.textContent).toContain('3 videos');
  });
});

describe('LibraryPhotoList grid row', () => {
  it('keeps a floor under the grid and scrubber so a tall card above cannot squeeze them to a sliver', async () => {
    const el = mountList(false);
    await settle();
    const scrubber = el.querySelector('[data-testid="timeline-scrubber"]')!;
    expect(scrubber.parentElement!.className).toMatch(/\bmin-h-96\b/);
  });
});

describe('LibraryPhotoList with no photos', () => {
  it('offers no Years, Months, Days switch for nothing to group', async () => {
    vi.mocked(api.getTimelineBuckets).mockResolvedValueOnce({
      granularity: 'month',
      buckets: [],
      undated_count: 0,
      total: 0,
      revision: 1,
    } as never);
    const el = mountList(false);
    await settle();
    expect(el.textContent).toContain('Nothing');
    expect(el.querySelector('[data-testid="timeline-zoom"]')).toBeNull();
  });

  it('offers the switch while there are photos', async () => {
    const el = mountList(false);
    await settle();
    expect(el.querySelector('[data-testid="timeline-zoom"]')).not.toBeNull();
  });
});

describe('LibraryPhotoList failed read', () => {
  const mountFailed = (clear: (() => void) | undefined) => {
    stubLayout(false);
    return mountUi(LibraryPhotoList, {
      title: 'Photos',
      filter: { ...NO_FILTER, folder: 'source/nas' },
      failedTitle: 'Your photos did not load',
      onclearfilters: clear,
      empty: snip('<p>Nothing</p>'),
    });
  };

  it('offers to take the filters off when the server refused the read, not only Retry', async () => {
    vi.mocked(api.getTimelineBuckets).mockRejectedValueOnce(
      new ApiError(400, '/library/timeline', {
        detail: 'This filter is not available yet.',
      }),
    );
    const clear = vi.fn();
    const el = mountFailed(clear);
    await settle();
    expect(el.querySelector('[data-testid="error-state"]')).not.toBeNull();
    const button = el.querySelector<HTMLButtonElement>(
      '[data-testid="list-clear-filters"]',
    )!;
    button.click();
    expect(clear).toHaveBeenCalledOnce();
  });

  it('offers Retry alone for a failure that is the server being down', async () => {
    vi.mocked(api.getTimelineBuckets).mockRejectedValueOnce(
      new ApiError(503, '/library/timeline', { detail: 'Try again.' }),
    );
    const el = mountFailed(() => {});
    await settle();
    expect(el.querySelector('[data-testid="error-state"]')).not.toBeNull();
    expect(el.querySelector('[data-testid="list-clear-filters"]')).toBeNull();
  });
});

describe('LibraryPhotoList opened again', () => {
  it('shows the months of the last visit at once, not the loading skeleton, while the counts are read again', async () => {
    mountList(false);
    await settle();
    // Leave the screen: its months are kept.
    document.body.innerHTML = '';
    const first = document.body.appendChild(document.createElement('div'));
    const visit = mount(LibraryPhotoList, {
      target: first,
      props: {
        title: 'Recently added',
        filter: NO_FILTER,
        failedTitle: 'x',
        empty: snip('<p>Nothing</p>'),
      },
    });
    await settle();
    unmount(visit);
    expect(timelineCache.size).toBe(1);

    vi.mocked(api.getTimelineBuckets).mockReturnValueOnce(new Promise(() => {}));
    const el = mountList(false);
    flushSync();
    expect(el.querySelector('[data-testid="timeline-loading"]')).toBeNull();
    expect(el.querySelector('[data-testid="timeline-grid"]')).not.toBeNull();
  });
});
