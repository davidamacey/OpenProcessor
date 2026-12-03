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
  default: (anchor: Node, props: { actions?: (a: Node) => void }) =>
    props.actions?.(anchor),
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
    rule: null,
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
});
