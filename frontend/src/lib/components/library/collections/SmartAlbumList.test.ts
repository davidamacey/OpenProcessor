import { describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { laidOut } from '$lib/test/layout';
import { mountUi } from '$lib/test/mountUi';
import SmartAlbumList from './SmartAlbumList.svelte';

const listSmartAlbums = vi.fn();
vi.mock('$lib/api_libraryCollections', () => ({
  listSmartAlbums: (...a: unknown[]) => listSmartAlbums(...a),
}));
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));

const card = (id: string, over: object) => ({
  smart_album_id: id,
  title: id,
  kind: 'smart_album',
  count: 3,
  count_capped: false,
  count_unknown: false,
  broken_reason: null,
  cover_url: null,
  redact: [],
  redact_pending: false,
  ...over,
});

describe('SmartAlbumList', () => {
  laidOut();

  it('shows a broken album with its reason beside the others', async () => {
    listSmartAlbums.mockResolvedValue({
      smart_albums: [
        card('good', {}),
        card('near', {
          count: 0,
          count_unknown: true,
          broken_reason: 'place: the landmark is gone',
        }),
      ],
      next_cursor: null,
    });
    const el = mountUi(SmartAlbumList, {});
    await new Promise((r) => setTimeout(r, 0));
    flushSync();
    const [good, near] = [
      ...el.querySelectorAll('[data-testid="smart-album-card"]'),
    ] as Element[];
    expect(good.textContent).toContain('3 photos');
    expect(near.textContent).toContain('place: the landmark is gone');
    expect(near.textContent).not.toContain('0 photos');
    expect(near.getAttribute('href')).toContain('near');
  });
});
