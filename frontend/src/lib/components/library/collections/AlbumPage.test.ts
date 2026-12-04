import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import AlbumPage from './AlbumPage.svelte';

const api = { getAlbum: vi.fn(), listAlbums: vi.fn(), deleteAlbum: vi.fn() };
vi.mock('$lib/api_libraryCollections', () => ({
  getAlbum: (...a: unknown[]) => api.getAlbum(...a),
  listAlbums: (...a: unknown[]) => api.listAlbums(...a),
  deleteAlbum: (...a: unknown[]) => api.deleteAlbum(...a),
}));
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));
vi.mock('$app/navigation', () => ({ goto: vi.fn() }));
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

beforeEach(() => {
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
    expect(q('page-back')!.textContent).toContain('All albums');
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
