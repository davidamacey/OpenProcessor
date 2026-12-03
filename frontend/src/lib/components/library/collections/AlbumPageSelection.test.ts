import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import type { Album } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import AlbumPage from './AlbumPage.svelte';

const getAlbum = vi.fn();
vi.mock('$lib/api_libraryCollections', () => ({
  getAlbum: (...a: unknown[]) => getAlbum(...a),
  listAlbums: vi.fn(),
  deleteAlbum: vi.fn(),
}));
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));
vi.mock('$app/navigation', () => ({ goto: vi.fn() }));
vi.mock('$app/state', () => ({ page: { url: new URL('http://x/') } }));
// The photo list is its own test; here it only draws what the page hands it.
vi.mock('$components/library/LibraryPhotoList.svelte', () => ({
  default: (
    anchor: Node,
    props: {
      selectionActs?: (a: Node, ctx: () => { run: () => void; busy: boolean }) => void;
    },
  ) => {
    props.selectionActs?.(anchor, () => ({ run: () => {}, busy: false }));
  },
}));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};

beforeEach(() => getAlbum.mockReset());

describe('AlbumPage selection acts', () => {
  it('Remove from album uses the remove-photo icon, not the zoom-out minus', async () => {
    getAlbum.mockResolvedValue({
      album_id: 'a1',
      title: 'Trip',
      kind: 'manual',
      description: null,
    } as unknown as Album);
    const el = mountUi(AlbumPage, { albumId: 'a1' });
    await settle();
    const remove = el.querySelector('[data-testid="remove-from-album"]')!;
    expect(remove.querySelector('svg.lucide-image-minus')).not.toBeNull();
    expect(remove.querySelector('svg.lucide-minus')).toBeNull();
  });
});
