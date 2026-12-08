import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import { stubSentinels } from '$lib/test/sentinel';
import * as api from '$lib/api_libraryCollections';
import { toastStore } from '$stores/toast.svelte';
import AddToAlbumDialog from './AddToAlbumDialog.svelte';

stubSentinels();
vi.mock('$lib/api_libraryCollections', async (original) => ({
  ...(await original<typeof import('$lib/api_libraryCollections')>()),
  listAlbums: vi.fn(),
  createAlbum: vi.fn(),
  addToAlbum: vi.fn(),
}));

const album = (album_id: string, title: string, kind = 'manual', member_count = 3) => ({
  album_id,
  kind,
  title,
  description: null,
  cover_url: null,
  sort: 'position',
  member_count,
  revision: 1,
});
const page = (albums: ReturnType<typeof album>[]) => ({
  albums,
  next_cursor: null,
  total: albums.length,
  total_capped: false,
  total_unknown: false,
});
const parts = [{ image_ids: ['p1', 'p2'], filter: null, buckets: null }];
const op = { dry_run: false, n_photos: 2, changes: {}, op_id: 'op-1', job_id: null };
const byId = (id: string) => document.querySelector<HTMLElement>(`[data-testid="${id}"]`);
const settle = async () => {
  for (let i = 0; i < 4; i++) await new Promise((r) => setTimeout(r, 0));
  flushSync();
};

beforeEach(() => {
  vi.mocked(api.listAlbums)
    .mockReset()
    .mockResolvedValue(
      page([
        album('fav', 'Favorites', 'favourites'),
        album('a1', 'Portugal'),
        album('a2', 'Alps'),
      ]) as never,
    );
  vi.mocked(api.createAlbum)
    .mockReset()
    .mockResolvedValue(album('a9', 'Winter') as never);
  vi.mocked(api.addToAlbum).mockReset().mockResolvedValue(op);
  toastStore.toasts = [];
});
afterEach(() => {
  document.body.innerHTML = '';
});

async function open(onclose = vi.fn()) {
  mountUi(AddToAlbumDialog, { parts, onclose });
  await settle();
  return onclose;
}

async function chooseAlbum(text: string) {
  const input = byId('add-album-choice-input') as HTMLInputElement;
  input.focus();
  flushSync();
  const row = [...document.querySelectorAll<HTMLElement>('[role="option"]')].find((o) =>
    o.textContent?.includes(text),
  )!;
  row.dispatchEvent(new MouseEvent('click', { bubbles: true }));
  flushSync();
}

describe('AddToAlbumDialog', () => {
  it('offers the albums you fill by hand and not Favorites', async () => {
    await open();
    (byId('add-album-choice-input') as HTMLInputElement).focus();
    flushSync();
    const rows = [...document.querySelectorAll('[role="option"]')].map(
      (o) => o.textContent,
    );
    expect(rows.join('|')).toContain('Portugal');
    expect(rows.join('|')).toContain('Alps');
    expect(rows.join('|')).not.toContain('Favorites');
  });

  it('adds the selection to the chosen album, tells how many and closes', async () => {
    const onclose = await open();
    expect((byId('add-album-apply') as HTMLButtonElement).disabled).toBe(true);
    await chooseAlbum('Alps');
    (byId('add-album-apply') as HTMLButtonElement).click();
    await settle();
    expect(api.addToAlbum).toHaveBeenCalledExactlyOnceWith('a2', {
      selection: parts[0],
      dry_run: false,
    });
    expect(toastStore.toasts.map((t) => t.text)).toEqual(['2 photos added to Alps']);
    expect(api.createAlbum).not.toHaveBeenCalled();
    expect(onclose).toHaveBeenCalledOnce();
  });

  it('makes a new album by its name, then adds to it', async () => {
    const onclose = await open();
    byId('add-album-new')!.click();
    flushSync();
    const name = byId('add-album-new-name') as HTMLInputElement;
    name.value = ' Winter ';
    name.dispatchEvent(new Event('input', { bubbles: true }));
    flushSync();
    (byId('add-album-apply') as HTMLButtonElement).click();
    await settle();
    expect(api.createAlbum).toHaveBeenCalledExactlyOnceWith({
      title: 'Winter',
      description: null,
      sort: 'position',
    });
    expect(api.addToAlbum).toHaveBeenCalledExactlyOnceWith('a9', {
      selection: parts[0],
      dry_run: false,
    });
    expect(onclose).toHaveBeenCalledOnce();
  });

  it('starts on the new album form when you have no album yet', async () => {
    vi.mocked(api.listAlbums).mockResolvedValue(
      page([album('fav', 'Favorites', 'favourites')]) as never,
    );
    await open();
    expect(byId('add-album-new-name')).not.toBeNull();
    expect(byId('add-album-choice-input')).toBeNull();
  });

  it('keeps the dialog open and shows the reason when the add is refused', async () => {
    vi.mocked(api.addToAlbum).mockRejectedValue(new Error('The album was deleted.'));
    const onclose = await open();
    await chooseAlbum('Portugal');
    (byId('add-album-apply') as HTMLButtonElement).click();
    await settle();
    expect(onclose).not.toHaveBeenCalled();
    expect(toastStore.toasts.some((t) => t.kind === 'error')).toBe(true);
  });
});
