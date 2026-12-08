import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import CalendarAlbumAddPhotos from './CalendarAlbumAddPhotos.svelte';

const getSmartAlbumCandidates = vi.fn();
const addToSmartAlbum = vi.fn();
vi.mock('$lib/api_libraryCollections', () => ({
  getSmartAlbumCandidates: (...a: unknown[]) => getSmartAlbumCandidates(...a),
  addToSmartAlbum: (...a: unknown[]) => addToSmartAlbum(...a),
}));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};

beforeEach(() => {
  getSmartAlbumCandidates.mockReset();
  addToSmartAlbum.mockReset();
});

describe('CalendarAlbumAddPhotos', () => {
  it('reads the album candidates and adds the chosen ones, handing the album back', async () => {
    getSmartAlbumCandidates.mockResolvedValue({
      smart_album_id: 'a1',
      photos: [{ image_id: 'p1', alt: 'Photo p1', thumbnail_url: '/t/p1', mark: null }],
      next_cursor: null,
    });
    addToSmartAlbum.mockResolvedValue({ smart_album_id: 'a1', n_added: 1 });
    const onadded = vi.fn();
    mountUi(CalendarAlbumAddPhotos, { smartAlbumId: 'a1', onadded, onclose: vi.fn() });
    await settle();
    expect(getSmartAlbumCandidates.mock.calls[0]!.slice(0, 2)).toEqual(['a1', null]);
    document.querySelector<HTMLInputElement>('[data-image-id="p1"]')!.click();
    flushSync();
    document
      .querySelector<HTMLButtonElement>('[data-testid="add-photos-submit"]')!
      .click();
    await settle();
    expect(addToSmartAlbum).toHaveBeenCalledExactlyOnceWith('a1', ['p1']);
    expect(onadded).toHaveBeenCalledExactlyOnceWith(['p1'], {
      smart_album_id: 'a1',
      n_added: 1,
    });
  });
});
