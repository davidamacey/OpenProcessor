import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { goto } from '$app/navigation';
import { ApiError } from '$lib/api_errors';
import { photoTile } from '$lib/test/fixtures/libraryWire';
import { laidOut } from '$lib/test/layout';
import { mountUi } from '$lib/test/mountUi';
import { toastStore } from '$stores/toast.svelte';
import AlbumPage from './AlbumPage.svelte';

const api = {
  getAlbum: vi.fn(),
  listAlbums: vi.fn(),
  deleteAlbum: vi.fn(),
  getAlbumPhotos: vi.fn(),
  reorderAlbum: vi.fn(),
};
vi.mock('$lib/api_libraryCollections', () => ({
  getAlbum: (...a: unknown[]) => api.getAlbum(...a),
  listAlbums: (...a: unknown[]) => api.listAlbums(...a),
  deleteAlbum: (...a: unknown[]) => api.deleteAlbum(...a),
  getAlbumPhotos: (...a: unknown[]) => api.getAlbumPhotos(...a),
  reorderAlbum: (...a: unknown[]) => api.reorderAlbum(...a),
}));
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));
vi.mock('$app/navigation', () => ({ goto: vi.fn(), afterNavigate: vi.fn() }));
vi.mock('$components/library/LibraryPhotoList.svelte', async () => ({
  default: (await import('$lib/test/ListActionsProbe.svelte')).default,
}));
const openPrint = vi.fn();
vi.mock('$components/library/prints/openPrintCreate', async (orig) => ({
  ...(await orig<object>()),
  openPrintCreate: (...a: unknown[]) => openPrint(...a),
}));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};

laidOut();

beforeEach(() => {
  toastStore.toasts = [];
  for (const f of Object.values(api)) f.mockReset();
  openPrint.mockReset();
});

describe('AlbumPage', () => {
  it('keeps the page header acts of a hand-made album and adds Make a book or calendar', async () => {
    api.getAlbum.mockResolvedValue({
      album_id: 'a1',
      title: 'Summer',
      kind: 'manual',
      description: null,
      member_count: 4,
    });
    const el = mountUi(AlbumPage, { albumId: 'a1' });
    await settle();
    const q = (id: string) => el.querySelector<HTMLElement>(`[data-testid="${id}"]`);
    expect(q('edit-album')).not.toBeNull();
    expect(q('delete-album')).not.toBeNull();
    expect(q('page-back')!.textContent).toContain('Albums');
    q('album-print')!.click();
    expect(openPrint).toHaveBeenCalledWith(
      { memory_id: null, album_id: 'a1', range: null, selection: null },
      'Summer',
    );
  });

  it('offers no print or share act while the album is empty', async () => {
    api.getAlbum.mockResolvedValue({
      album_id: 'a2',
      title: 'Empty',
      kind: 'manual',
      description: null,
      member_count: 0,
    });
    const el = mountUi(AlbumPage, { albumId: 'a2' });
    await settle();
    const q = (id: string) => el.querySelector<HTMLElement>(`[data-testid="${id}"]`);
    expect(q('album-print')).toBeNull();
    expect(q('share-album')).toBeNull();
    expect(q('edit-album')).not.toBeNull();
  });
});

const q = (id: string) => document.querySelector<HTMLElement>(`[data-testid="${id}"]`);

const byHand = (over: Record<string, unknown> = {}) => ({
  album_id: 'a1',
  title: 'Summer',
  kind: 'manual',
  description: null,
  sort: 'position',
  member_count: 3,
  revision: 4,
  ...over,
});

const inOrder = (ids: string[]) => ({
  bucket: '',
  photos: ids.map((id) => photoTile(id)),
  next_cursor: null,
  total: ids.length,
  total_capped: false,
  total_unknown: false,
});

const shownOrder = () =>
  [...document.querySelectorAll('[data-testid="arrange-tile"]')].map((t) =>
    t.getAttribute('data-image-id'),
  );

const later = () =>
  document.querySelectorAll<HTMLButtonElement>('[data-testid="move-later"]');

async function openArrange() {
  mountUi(AlbumPage, { albumId: 'a1' });
  await vi.waitFor(() => expect(q('arrange-album')).not.toBeNull());
  q('arrange-album')!.click();
  await vi.waitFor(() => expect(shownOrder()).toEqual(['p1', 'p2', 'p3']));
}

describe('AlbumPage: the order I set', () => {
  it.each([
    ['newest first', { sort: 'taken_desc' }],
    ['one photo', { member_count: 1 }],
    ['the favorites album', { kind: 'favourites' }],
  ])('offers no Arrange for %s', async (_name, over) => {
    api.getAlbum.mockResolvedValue(byHand(over));
    mountUi(AlbumPage, { albumId: 'a1' });
    await vi.waitFor(() =>
      expect(document.querySelector('h1')!.textContent).toBe('Summer'),
    );
    expect(q('arrange-album')).toBeNull();
  });

  it('moves a photo with the revision that was read, then with the served one', async () => {
    api.getAlbum.mockResolvedValue(byHand());
    api.getAlbumPhotos.mockResolvedValue(inOrder(['p1', 'p2', 'p3']));
    api.reorderAlbum
      .mockResolvedValueOnce(byHand({ revision: 5 }))
      .mockResolvedValueOnce(byHand({ revision: 6 }));
    await openArrange();
    expect(api.getAlbumPhotos).toHaveBeenCalledWith('a1', null);

    later()[0]!.click();
    await vi.waitFor(() => expect(shownOrder()).toEqual(['p2', 'p1', 'p3']));
    expect(api.reorderAlbum).toHaveBeenLastCalledWith('a1', {
      image_ids: ['p1'],
      after_image_id: 'p2',
      expected_revision: 4,
    });

    document
      .querySelectorAll<HTMLButtonElement>('[data-testid="move-earlier"]')[1]!
      .click();
    await vi.waitFor(() => expect(shownOrder()).toEqual(['p1', 'p2', 'p3']));
    expect(api.reorderAlbum).toHaveBeenLastCalledWith('a1', {
      image_ids: ['p1'],
      after_image_id: null,
      expected_revision: 5,
    });

    q('arrange-done')!.click();
    await vi.waitFor(() => expect(q('arrange-album')).not.toBeNull());
  });

  it('says why a move was refused and reads the album and its photos again', async () => {
    api.getAlbum
      .mockResolvedValueOnce(byHand())
      .mockResolvedValue(byHand({ revision: 9 }));
    api.getAlbumPhotos.mockResolvedValue(inOrder(['p1', 'p2', 'p3']));
    api.reorderAlbum.mockRejectedValueOnce(
      new ApiError(409, '/x', {
        detail: 'This album changed while you were editing it.',
      }),
    );
    await openArrange();
    // What the server holds now: the page and Arrange have both read the old order.
    api.getAlbumPhotos.mockResolvedValue(inOrder(['p3', 'p1', 'p2']));

    later()[0]!.click();
    await vi.waitFor(() => expect(shownOrder()).toEqual(['p3', 'p1', 'p2']));
    expect(toastStore.toasts.map((t) => t.text)).toEqual([
      'This album changed while you were editing it.',
    ]);

    api.reorderAlbum.mockResolvedValueOnce(byHand({ revision: 10 }));
    later()[0]!.click();
    await vi.waitFor(() => expect(api.reorderAlbum).toHaveBeenCalledTimes(2));
    expect(api.reorderAlbum.mock.calls[1]![1].expected_revision).toBe(9);
  });
});

describe('AlbumPage: the album in its own order', () => {
  const tiles = () =>
    [...document.querySelectorAll('[data-testid="photo-tile"]')].map((t) =>
      t.getAttribute('data-image-id'),
    );

  for (const sort of ['position', 'taken_asc']) {
    it(`shows the photos of a "${sort}" album as the album serves them`, async () => {
      api.getAlbum.mockResolvedValue(byHand({ sort }));
      api.getAlbumPhotos.mockResolvedValue(inOrder(['p3', 'p1', 'p2']));
      mountUi(AlbumPage, { albumId: 'a1' });
      await vi.waitFor(() => expect(tiles()).toEqual(['p3', 'p1', 'p2']));
      expect(api.getAlbumPhotos.mock.calls[0]!.slice(0, 2)).toEqual(['a1', null]);
    });
  }

  it('opens a photo with the album as the list the viewer walks', async () => {
    api.getAlbum.mockResolvedValue(byHand({ sort: 'taken_asc' }));
    api.getAlbumPhotos.mockResolvedValue(inOrder(['p3', 'p1']));
    mountUi(AlbumPage, { albumId: 'a1' });
    await vi.waitFor(() => expect(tiles().length).toBe(2));
    document.querySelector<HTMLElement>('[data-testid="photo-tile"]')!.click();
    const to = String(vi.mocked(goto).mock.calls.at(-1)![0]);
    expect(to).toContain('/library/photo/p3');
    expect(to).toContain('context=album%3Aa1');
  });
});
