import { flushSync } from 'svelte';
import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('$lib/api_sharing', () => ({
  getSharedAlbum: vi.fn(),
  getSharedPhotos: vi.fn(),
  getSharedPhoto: vi.fn(),
  getShareActivity: vi.fn(),
  orderSharedAlbum: vi.fn(),
  removeSharedPhotos: vi.fn(),
  leaveSharedAlbum: vi.fn(),
  editSharedAlbum: vi.fn(),
}));
vi.mock('$app/navigation', () => ({ goto: vi.fn() }));
import { goto } from '$app/navigation';
import {
  getSharedAlbum,
  getSharedPhotos,
  leaveSharedAlbum,
  orderSharedAlbum,
  removeSharedPhotos,
} from '$lib/api_sharing';
import { sharedAlbum, sharedPhoto } from '$lib/test/fixtures/sharingRecipient';
import { mountUi } from '$lib/test/mountUi';
import SharedAlbumPage from './SharedAlbumPage.svelte';

afterEach(() => {
  for (const f of [
    getSharedAlbum,
    getSharedPhotos,
    orderSharedAlbum,
    removeSharedPhotos,
    leaveSharedAlbum,
  ])
    vi.mocked(f).mockReset();
});

class Observer {
  observe(): void {}
  unobserve(): void {}
  disconnect(): void {}
}
vi.stubGlobal('ResizeObserver', Observer);
vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockReturnValue(1000);

const q = (id: string) => document.querySelector<HTMLElement>(`[data-testid=${id}]`);

async function open(
  album = sharedAlbum(),
  photos = [sharedPhoto('p1'), sharedPhoto('p2')],
) {
  vi.mocked(getSharedAlbum).mockResolvedValue(album);
  vi.mocked(getSharedPhotos).mockResolvedValue({
    photos,
    next_cursor: null,
    total: photos.length,
    total_capped: false,
    total_unknown: false,
  });
  mountUi(SharedAlbumPage, { shareId: album.share_id });
  await vi.waitFor(() => expect(q('album-acts')).not.toBeNull());
}

describe('SharedAlbumPage header and grid', () => {
  it('says who shared the album, counts the photos once and offers the tile-size slider', async () => {
    await open(sharedAlbum({ owner_name: 'Sam' }));
    await vi.waitFor(() => expect(q('album-shown')).not.toBeNull());
    const header =
      document.querySelector('h1')!.parentElement!.parentElement!.textContent!;
    expect(header).toContain('Shared by Sam');
    expect(document.body.textContent!.match(/2 photos/g)).toHaveLength(1);
    expect(q('tile-size')).not.toBeNull();
  });
});

describe('SharedAlbumPage acts follow the served flags', () => {
  it('a viewer who cannot add, edit or leave sees none of those acts', async () => {
    await open(
      sharedAlbum({ role: 'viewer', can_add: false, can_edit: false, can_leave: false }),
    );
    for (const id of [
      'add-photos',
      'arrange-photos',
      'edit-album',
      'leave-album',
      'select-photos',
    ])
      expect(q(id), id).toBeNull();
    expect(q('open-activity')).not.toBeNull();
  });

  it('a contributor adds photos and leaves, and selects only when a photo can be removed', async () => {
    await open(sharedAlbum({ can_add: true, can_leave: true }), [
      sharedPhoto('p1', { can_remove: true }),
      sharedPhoto('p2'),
    ]);
    expect(q('add-photos')).not.toBeNull();
    expect(q('leave-album')).not.toBeNull();
    expect(q('select-photos')).not.toBeNull();
    expect(q('arrange-photos')).toBeNull();
  });

  it('shows who added each photo as text', async () => {
    await open(sharedAlbum(), [
      sharedPhoto('p1', { added_by: { kind: 'guest', name: 'Gran' } }),
    ]);
    await vi.waitFor(() => expect(q('added-by')).not.toBeNull());
    expect(q('added-by')!.textContent!.trim()).toBe('Gran');
  });
});

describe('SharedAlbumPage writes', () => {
  it('moves a photo one place with the revision that was read', async () => {
    await open(sharedAlbum({ can_edit: true, revision: 7 }), [
      sharedPhoto('p1'),
      sharedPhoto('p2'),
      sharedPhoto('p3'),
    ]);
    vi.mocked(orderSharedAlbum).mockResolvedValue(sharedAlbum({ revision: 8 }));
    q('arrange-photos')!.click();
    flushSync();
    const later = document.querySelectorAll<HTMLButtonElement>(
      '[data-testid=move-later]',
    );
    later[0]!.click();
    await vi.waitFor(() => expect(orderSharedAlbum).toHaveBeenCalled());
    expect(orderSharedAlbum).toHaveBeenCalledWith(expect.any(String), {
      image_ids: ['p1'],
      after_image_id: 'p2',
      expected_revision: 7,
    });
    await vi.waitFor(() =>
      expect(
        [...document.querySelectorAll('[data-testid=shared-tile]')].map((t) =>
          t.getAttribute('data-image-id'),
        ),
      ).toEqual(['p2', 'p1', 'p3']),
    );
  });

  it('removes the chosen photos only after one confirmation', async () => {
    await open(sharedAlbum({ can_remove_any: true }), [
      sharedPhoto('p1', { can_remove: true }),
      sharedPhoto('p2', { can_remove: true }),
    ]);
    vi.mocked(removeSharedPhotos).mockResolvedValue(sharedAlbum({ photo_count: 1 }));
    q('select-photos')!.click();
    flushSync();
    document
      .querySelectorAll<HTMLButtonElement>('[data-testid=shared-photo]')[0]!
      .click();
    flushSync();
    q('remove-selected')!.click();
    flushSync();
    expect(removeSharedPhotos).not.toHaveBeenCalled();
    const confirm = [...document.querySelectorAll<HTMLButtonElement>('button')].find(
      (b) => b.textContent?.includes('Remove 1 photo'),
    )!;
    confirm.click();
    await vi.waitFor(() =>
      expect(removeSharedPhotos).toHaveBeenCalledWith(expect.any(String), {
        image_ids: ['p1'],
      }),
    );
  });

  it('leaves after confirming and goes back to the list', async () => {
    await open(sharedAlbum({ can_leave: true }));
    vi.mocked(leaveSharedAlbum).mockResolvedValue(undefined);
    q('leave-album')!.click();
    flushSync();
    expect(leaveSharedAlbum).not.toHaveBeenCalled();
    [...document.querySelectorAll<HTMLButtonElement>('button')]
      .filter((b) => b.textContent?.trim() === 'Leave album')
      .at(-1)!
      .click();
    await vi.waitFor(() => expect(goto).toHaveBeenCalledWith('/shared'));
  });
});

describe('SharedAlbumPage header', () => {
  it('says who shares it, counts the photos once and offers the tile size', async () => {
    await open(sharedAlbum({ owner_name: 'Sam', photo_count: 2 }));
    const header = document.querySelector('h1')!.closest('header, div')!.parentElement!;
    expect(header.textContent).toContain('Shared by Sam');
    expect(document.body.textContent!.match(/2 photos/g)).toHaveLength(1);
    expect(q('tile-size')).not.toBeNull();
  });
});
