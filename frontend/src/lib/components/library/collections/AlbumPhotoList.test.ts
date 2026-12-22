import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import type { Album } from '$contracts/ts/libraryWire';
import * as api from '$lib/api_library';
import { NO_FILTER } from '$lib/library/timelineStore.svelte';
import { mountUi, snip } from '$lib/test/mountUi';
import AlbumPhotoList from './AlbumPhotoList.svelte';

vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));
vi.mock('$app/navigation', () => ({
  goto: vi.fn(),
  afterNavigate: vi.fn(),
  beforeNavigate: vi.fn(),
}));
vi.mock('$lib/api_library', async () => {
  const done = {
    dry_run: false,
    n_photos: 1,
    changes: {},
    op_id: null,
    job_id: null,
  };
  return {
    ...(await vi.importActual<typeof import('$lib/api_library')>('$lib/api_library')),
    postAnnotations: vi.fn().mockResolvedValue(done),
    postTrash: vi.fn().mockResolvedValue(done),
  };
});
vi.mock('$lib/api_libraryCollections', () => ({
  getAlbumPhotos: vi.fn().mockResolvedValue({
    bucket: '',
    photos: [{ image_id: 'p1', thumbnail_url: '/t/p1', aspect: 1.5 }],
    next_cursor: null,
    total: 7,
    total_capped: false,
    total_unknown: false,
  }),
}));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const key = async (init: KeyboardEventInit, target: Element = document.body) => {
  target.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, ...init }));
  await settle();
};
const filter = { ...NO_FILTER, album: 'a1' };

async function open(): Promise<HTMLElement> {
  const el = mountUi(AlbumPhotoList, {
    album: { album_id: 'a1', title: 'Trip', revision: 1, member_count: 7 } as Album,
    back: { label: 'Albums', href: '/library/albums' },
    filter,
    actions: snip('<span></span>'),
    empty: snip('<span></span>'),
    selectionActs: snip('<span></span>'),
  });
  await settle();
  return el;
}

beforeEach(() => {
  vi.mocked(api.postAnnotations).mockClear();
  vi.mocked(api.postTrash).mockClear();
});

describe('AlbumPhotoList', () => {
  it('Select all chooses the whole album and Deselect all clears it', async () => {
    const el = await open();
    const button = () =>
      el.querySelector<HTMLButtonElement>('[data-testid="album-select-all"]')!;
    expect(button().textContent?.trim()).toBe('Select all');
    button().click();
    await settle();
    expect(el.querySelector('[data-testid="bulk-count"]')?.textContent).toContain(
      '7 photos selected',
    );
    expect(button().textContent?.trim()).toBe('Deselect all');
    button().click();
    await settle();
    expect(el.querySelector('[data-testid="library-bulk-bar"]')).toBeNull();
  });

  it('takes the Favorite and Trash keys on the selection', async () => {
    await open();
    await key({ key: 'a', ctrlKey: true });
    await key({ key: 'f' });
    expect(api.postAnnotations).toHaveBeenCalledWith(
      expect.objectContaining({
        selection: { image_ids: null, filter, buckets: null },
        set: expect.objectContaining({ favourite: true }),
      }),
    );
    await key({ key: 'a', ctrlKey: true });
    await key({ key: 'Delete' });
    expect(api.postTrash).toHaveBeenCalledWith({
      selection: { image_ids: null, filter, buckets: null },
      dry_run: false,
    });
  });

  it('takes the keys on the focused photo while nothing is selected', async () => {
    const el = await open();
    const focused = document.createElement('button');
    focused.dataset.imageId = 'p9';
    el.appendChild(focused);
    focused.focus();
    await key({ key: 'Delete' }, focused);
    expect(api.postTrash).toHaveBeenCalledWith({
      selection: { image_ids: ['p9'], filter: null, buckets: null },
      dry_run: false,
    });
  });
});
