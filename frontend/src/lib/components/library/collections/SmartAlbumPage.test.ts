import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import type { SmartAlbum } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import SmartAlbumPage from './SmartAlbumPage.svelte';

const getSmartAlbum = vi.fn();
vi.mock('$lib/api_libraryCollections', () => ({
  getSmartAlbum: (...a: unknown[]) => getSmartAlbum(...a),
  getRuleSchema: vi.fn().mockResolvedValue({ fields: [] }),
  deleteSmartAlbum: vi.fn(),
  removeFromSmartAlbum: vi.fn(),
  setSmartAlbumMode: vi.fn(),
}));
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));
vi.mock('$app/navigation', () => ({ goto: vi.fn() }));
vi.mock('$app/state', () => ({ page: { url: new URL('http://x/') } }));
// The photo list is its own test; here it only draws the page's own buttons and back link.
vi.mock('$components/library/LibraryPhotoList.svelte', () => ({
  default: (
    anchor: Node,
    props: {
      actions?: (a: Node) => void;
      empty?: (a: Node) => void;
      selectionActs?: (a: Node, ctx: () => { run: () => void; busy: boolean }) => void;
    },
  ) => {
    props.actions?.(anchor);
    props.empty?.(anchor);
    props.selectionActs?.(anchor, () => ({ run: () => {}, busy: false }));
  },
}));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const album = (over: Partial<SmartAlbum> = {}) =>
  ({
    smart_album_id: 'sa1',
    title: 'Easter weekend',
    kind: 'calendar_album',
    mode: 'sync',
    rule: { match: 'all', rules: [{ field: 'favourite', op: 'is', value: true }] },
    calendar_event: null,
    n_added: 0,
    n_removed: 0,
    ...over,
  }) as unknown as SmartAlbum;

beforeEach(() => getSmartAlbum.mockReset());

describe('SmartAlbumPage actions', () => {
  it('Delete is a plain button with the trash icon, as on an album, and none is filled', async () => {
    getSmartAlbum.mockResolvedValue(album());
    const el = mountUi(SmartAlbumPage, { smartAlbumId: 'sa1' });
    await settle();
    const del = el.querySelector('[data-testid="delete-smart-album"]')!;
    expect(del.className).not.toContain('btn-danger');
    expect(del.querySelector('svg')).not.toBeNull();
    expect(el.querySelectorAll('.btn-primary')).toHaveLength(0);
  });

  it('a rule album keeps Edit rule as its one filled button beside a plain Delete', async () => {
    getSmartAlbum.mockResolvedValue(album({ kind: 'smart_album' }));
    const el = mountUi(SmartAlbumPage, { smartAlbumId: 'sa1' });
    await settle();
    expect(
      [...el.querySelectorAll('.btn-primary')].map((b) => b.getAttribute('data-testid')),
    ).toEqual(['edit-rule']);
  });

  it('the mode control names what it sets, so it does not read like an act', async () => {
    getSmartAlbum.mockResolvedValue(album());
    const el = mountUi(SmartAlbumPage, { smartAlbumId: 'sa1' });
    await settle();
    expect(
      el.querySelector('[data-testid="album-mode-toggle"]')!.textContent!.trim(),
    ).toBe('Album mode: Follow the entry');
  });

  it('an empty rule album offers Edit rule in its empty state, as a plain button', async () => {
    getSmartAlbum.mockResolvedValue(album({ kind: 'smart_album' }));
    const el = mountUi(SmartAlbumPage, { smartAlbumId: 'sa1' });
    await settle();
    const empty = el.querySelector('[data-testid="empty-state"]')!;
    const edit = empty.querySelector('[data-testid="empty-edit-rule"]')!;
    expect(edit.textContent).toContain('Edit rule');
    expect(edit.className).not.toContain('btn-primary');
    expect(empty.textContent).not.toContain('above');
  });

  it('an empty calendar album has no rule to edit', async () => {
    getSmartAlbum.mockResolvedValue(album());
    const el = mountUi(SmartAlbumPage, { smartAlbumId: 'sa1' });
    await settle();
    expect(el.querySelector('[data-testid="empty-edit-rule"]')).toBeNull();
  });

  it('Take out of album uses the remove-photo icon, not the zoom-out minus', async () => {
    getSmartAlbum.mockResolvedValue(album());
    const el = mountUi(SmartAlbumPage, { smartAlbumId: 'sa1' });
    await settle();
    const take = el.querySelector('[data-testid="take-out-of-album"]')!;
    expect(take.querySelector('svg.lucide-image-minus')).not.toBeNull();
    expect(take.querySelector('svg.lucide-minus')).toBeNull();
  });
});

describe('SmartAlbumPage saved search', () => {
  it('opens a saved search in Search and never mounts the timeline listing', async () => {
    const { goto } = await import('$app/navigation');
    vi.mocked(goto).mockClear();
    getSmartAlbum.mockResolvedValue(
      album({ kind: 'saved_search', smart_album_id: 'ss1' }),
    );
    const el = mountUi(SmartAlbumPage, { smartAlbumId: 'ss1' });
    await settle();
    expect(goto).toHaveBeenCalledWith(
      expect.stringContaining('/library/search?saved_search=ss1'),
      { replaceState: true },
    );
    expect(el.querySelector('[data-testid="delete-smart-album"]')).toBeNull();
    expect(el.querySelector('[data-testid="smart-album-loading"]')).not.toBeNull();
  });
});
