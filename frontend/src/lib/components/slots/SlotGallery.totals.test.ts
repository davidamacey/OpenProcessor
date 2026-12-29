/**
 * The region gallery's count chip reads both totals as served: exact, "10,000+" when the server
 * stopped counting at its cap, "many" when it did not finish. The "some boxes not listed" note is
 * gone with `rows_truncated`.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { mount, unmount, flushSync } from 'svelte';
import SlotGallery from './SlotGallery.svelte';
import { createSlotGalleryController } from '$lib/slots/slotGalleryController.svelte';
import { widgetTagSlot } from '$lib/test/fixtures/regionSlot';

vi.mock('$lib/api_regions', async () => {
  const actual =
    await vi.importActual<typeof import('$lib/api_regions')>('$lib/api_regions');
  return { ...actual, getRegionClusters: vi.fn(), getRegions: vi.fn() };
});
import { getRegions } from '$lib/api_regions';

const ROW = {
  crop_id: 'c1',
  id: 'c1',
  bbox_norm: [0, 0, 1, 1],
  region_box_id: 'b1',
  row_key: 'c1#b1',
  thumbnail_url: '/t/b1',
  updated_at: '2026-10-03T00:00:00Z',
};

let target: HTMLDivElement;
let instance: unknown;

vi.stubGlobal(
  'IntersectionObserver',
  class {
    observe(): void {}
    unobserve(): void {}
    disconnect(): void {}
  },
);

afterEach(() => {
  if (instance) unmount(instance);
  instance = undefined;
  target?.remove();
});

async function chip(page: Record<string, unknown>): Promise<string> {
  vi.mocked(getRegions).mockResolvedValue({
    items: [ROW],
    total: 1,
    total_capped: false,
    total_unknown: false,
    total_rows: 1,
    total_rows_capped: false,
    total_rows_unknown: false,
    next_cursor: null,
    limit: 50,
    ...page,
  } as never);
  const gallery = createSlotGalleryController(widgetTagSlot);
  await gallery.loadFirst();
  target = document.createElement('div');
  document.body.appendChild(target);
  instance = mount(SlotGallery, { target, props: { gallery } } as never);
  flushSync();
  const el = target.querySelector('[data-testid="slot-gallery-count"]');
  expect(el).not.toBeNull();
  return (el?.textContent ?? '').replace(/\s+/g, ' ').trim();
}

describe('SlotGallery counts as served', () => {
  it('says no count before the first page is read', () => {
    const gallery = createSlotGalleryController(widgetTagSlot);
    target = document.createElement('div');
    document.body.appendChild(target);
    instance = mount(SlotGallery, { target, props: { gallery } } as never);
    flushSync();
    expect(target.querySelector('[data-testid="slot-gallery-count"]')).toBeNull();
  });

  it('an exact page reads loaded / total', async () => {
    expect(await chip({})).toBe('1 / 1 listed');
  });

  it('a capped item total reads 10,000+', async () => {
    const text = await chip({
      total: 10000,
      total_capped: true,
      total_rows: 10000,
      total_rows_capped: true,
    });
    expect(text).toBe('1 / 10,000+ listed');
  });

  it('an unfinished item count reads many, never the zero the server sent', async () => {
    const text = await chip({
      total: 0,
      total_unknown: true,
      total_rows: 0,
      total_rows_unknown: true,
    });
    expect(text).toBe('1 / many listed');
    expect(text).not.toContain('0');
  });

  it('boxes and items are counted apart, each as served', async () => {
    const text = await chip({
      total: 12,
      total_rows: 10000,
      total_rows_capped: true,
    });
    expect(text).toBe('1 / 10,000+ boxes listed (12 items)');
  });

  it('an unfinished row count beside an exact item count reads many boxes', async () => {
    const text = await chip({ total: 12, total_rows: 0, total_rows_unknown: true });
    expect(text).toBe('1 / many boxes listed (12 items)');
  });

  it('has no truncated-rows note', async () => {
    await chip({ rows_truncated: true });
    expect(target.querySelector('[data-testid="rows-truncated"]')).toBeNull();
  });
});
