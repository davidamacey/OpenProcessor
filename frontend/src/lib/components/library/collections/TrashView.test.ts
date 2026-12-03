import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import type { TrashPage } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import TrashView from './TrashView.svelte';

const listTrash = vi.fn();
vi.mock('$lib/api_libraryCollections', () => ({
  listTrash: (...a: unknown[]) => listTrash(...a),
  emptyTrash: vi.fn(),
  restorePhotos: vi.fn(),
}));
vi.mock('$lib/api_libraryVideo', () => ({ moveTracks: vi.fn(), moveVideos: vi.fn() }));
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const page = (over: Partial<TrashPage> = {}): TrashPage => ({
  next_cursor: null,
  total: 0,
  total_capped: false,
  total_unknown: false,
  photos: [],
  tracks: [],
  n_tracks: 2,
  retention_days: 30,
  ...over,
});
const tile = (id: string) => ({
  image_id: id,
  thumbnail_url: `/t/${id}`,
  alt: id,
  days_left: 5,
  aspect: 1.5,
});

beforeEach(() => listTrash.mockReset());

describe('TrashView', () => {
  it('an empty photo tab says there are no photos, not that the trash is empty while tracks wait', async () => {
    listTrash.mockResolvedValue(page());
    const el = mountUi(TrashView);
    await settle();
    expect(el.querySelector('[data-testid="empty-state"]')!.textContent).toContain(
      'No photos in the trash',
    );
    expect(el.textContent).not.toContain('The trash is empty');
  });

  it('Show more names what it loads and how far the list is', async () => {
    listTrash.mockResolvedValue(
      page({ total: 450, next_cursor: 'c2', photos: [tile('p1'), tile('p2')] as never }),
    );
    const el = mountUi(TrashView);
    await settle();
    expect(el.querySelector('[data-testid="show-more-count"]')!.textContent).toBe(
      'Showing 2 of 450 photos',
    );
    expect(el.querySelector('[data-testid="load-more"]')!.textContent!.trim()).toBe(
      'Show more photos',
    );
  });

  it('the Photos tab badge reads the capped total as the header does, formatted', async () => {
    listTrash.mockResolvedValue(
      page({
        total: 10000,
        total_capped: true,
        next_cursor: 'c2',
        photos: [tile('p1')] as never,
      }),
    );
    const el = mountUi(TrashView);
    await settle();
    expect(el.querySelector('header')!.textContent).toContain('10,000+ photos');
    const tab = [...el.querySelectorAll('[role="tab"]')].find((t) =>
      t.textContent?.includes('Photos'),
    )!;
    expect(tab.textContent).toContain('10,000+');
    expect(tab.textContent).not.toContain('10000');
  });

  it('an empty tab keeps Empty trash and the retention sentence while other tabs hold items, and its link says where it goes', async () => {
    listTrash.mockResolvedValue(page());
    const el = mountUi(TrashView);
    await settle();
    expect(el.querySelector('[data-testid="empty-trash"]')).not.toBeNull();
    expect(el.querySelector('[data-testid="trash-select-all"]')).toBeNull();
    expect(el.textContent).toContain('erased 30 days after it was trashed');
    const link = el.querySelector('[data-testid="empty-state"] a')!;
    expect(link.textContent!.trim()).toBe('Back to the library');
  });

  it('a trash with nothing in any tab offers no Empty trash', async () => {
    listTrash.mockResolvedValue(page({ n_tracks: 0 }));
    const el = mountUi(TrashView);
    await settle();
    expect(el.querySelector('[data-testid="empty-trash"]')).toBeNull();
  });
});
