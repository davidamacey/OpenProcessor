import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import SavedSearchBar from './SavedSearchBar.svelte';

const getSmartAlbum = vi.fn();
const deleteSmartAlbum = vi.fn();
vi.mock('$lib/api_libraryCollections', () => ({
  getSmartAlbum: (...a: unknown[]) => getSmartAlbum(...a),
  deleteSmartAlbum: (...a: unknown[]) => deleteSmartAlbum(...a),
}));
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));
vi.mock('$app/navigation', () => ({ goto: vi.fn() }));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};

beforeEach(() => {
  getSmartAlbum.mockReset().mockResolvedValue({ title: 'Beach days' });
  deleteSmartAlbum.mockReset().mockResolvedValue(undefined);
});

describe('SavedSearchBar', () => {
  it('shows the name and an Edit rule link to the editor', async () => {
    const el = mountUi(SavedSearchBar, { smartAlbumId: 'ss1' });
    await settle();
    expect(el.querySelector('[data-testid="saved-search-title"]')!.textContent).toContain(
      'Beach days',
    );
    expect(
      el.querySelector('[data-testid="saved-search-edit"]')!.getAttribute('href'),
    ).toMatch(/\/library\/smart-albums\/ss1\?edit$/);
  });

  it('Delete asks once, deletes the album and goes to the smart albums', async () => {
    const { goto } = await import('$app/navigation');
    vi.mocked(goto).mockClear();
    const el = mountUi(SavedSearchBar, { smartAlbumId: 'ss1' });
    await settle();
    (el.querySelector('[data-testid="saved-search-delete"]') as HTMLElement).click();
    await settle();
    const confirm = [...document.querySelectorAll('button')].find(
      (b) =>
        b.textContent?.trim() === 'Delete saved search' && b.className.includes('danger'),
    ) as HTMLElement;
    confirm.click();
    await settle();
    expect(deleteSmartAlbum).toHaveBeenCalledWith('ss1');
    expect(goto).toHaveBeenCalledWith(expect.stringMatching(/\/library\/smart-albums$/));
  });

  it('shows no bar when the album cannot be read', async () => {
    getSmartAlbum.mockRejectedValue(new Error('gone'));
    const el = mountUi(SavedSearchBar, { smartAlbumId: 'ss1' });
    await settle();
    expect(el.querySelector('[data-testid="saved-search-bar"]')).toBeNull();
  });
});
