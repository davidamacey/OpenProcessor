/**
 * One thing's photo page: its title is the label the server serves for that thing (read with the
 * photos, not carried in the address), and a failed read of the label leaves the plain title.
 */
import { flushSync, mount, unmount } from 'svelte';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { listCache } from '$lib/listCache';

const api = vi.hoisted(() => ({
  getThing: vi.fn(),
  getThingPhotos: vi.fn(),
}));
vi.mock('$lib/api_libraryThings', () => api);

import ThingPhotos from '$components/library/things/ThingPhotos.svelte';
import { mountUi } from '$lib/test/mountUi';

class Observer {
  observe(): void {}
  unobserve(): void {}
  disconnect(): void {}
}
vi.stubGlobal('ResizeObserver', Observer);

const tile = (id: string) => ({
  image_id: id,
  aspect: 1.5,
  thumbhash: null,
  thumbnail_url: `/t/${id}`,
  taken_local: null,
  favourite: false,
  pick: 'none',
  badges: [],
  alt: id,
  stack_size: null,
});

const NO_PHOTOS = {
  photos: [],
  total: 0,
  total_capped: false,
  total_unknown: false,
  next_cursor: null,
  bucket: '',
};

const title = (el: HTMLElement) => el.querySelector('h1')?.textContent?.trim();

beforeEach(() => {
  api.getThing.mockReset();
  api.getThingPhotos.mockReset();
  api.getThingPhotos.mockResolvedValue(NO_PHOTOS);
  listCache.clear();
});

describe('ThingPhotos', () => {
  it('titles the page with the label the server serves for the thing', async () => {
    api.getThing.mockResolvedValue({ meaning_id: 'm-beach', label: 'Beach' });
    const el = mountUi(ThingPhotos, { thingId: 'm-beach' });
    await vi.waitFor(() => expect(title(el)).toBe('Beach'));
    expect(api.getThing).toHaveBeenCalledWith('m-beach', expect.anything());
  });

  it('keeps the plain title when the label could not be read', async () => {
    api.getThing.mockRejectedValue(new Error('down'));
    const el = mountUi(ThingPhotos, { thingId: 'm-beach' });
    await vi.waitFor(() => expect(api.getThing).toHaveBeenCalled());
    expect(title(el)).toBe('Photos of this thing');
  });

  it("says how many of the thing's photos are on screen at the foot of the list", async () => {
    api.getThing.mockResolvedValue({ meaning_id: 'm-beach', label: 'Beach' });
    api.getThingPhotos.mockResolvedValue({
      ...NO_PHOTOS,
      photos: [tile('p1'), tile('p2')],
      total: 285,
      next_cursor: 'c2',
    });
    const el = mountUi(ThingPhotos, { thingId: 'm-beach' });
    await vi.waitFor(() =>
      expect(el.querySelector('[data-testid="show-more-count"]')?.textContent).toBe(
        'Showing 2 of 285 photos',
      ),
    );
  });

  it('shows the photos of the last visit at once when the page is opened again', async () => {
    api.getThing.mockResolvedValue({ meaning_id: 'm-beach', label: 'Beach' });
    api.getThingPhotos.mockResolvedValue({
      ...NO_PHOTOS,
      photos: [tile('p1'), tile('p2')],
      total: 2,
    });
    const first = document.body.appendChild(document.createElement('div'));
    const visit = mount(ThingPhotos, { target: first, props: { thingId: 'm-beach' } });
    await vi.waitFor(() => expect(first.textContent).toContain('2 photos'));
    unmount(visit);
    first.remove();

    // The server is slow the second time: the rows are there before it answers.
    api.getThingPhotos.mockReturnValue(new Promise(() => {}));
    const el = mountUi(ThingPhotos, { thingId: 'm-beach' });
    flushSync();
    expect(el.textContent).toContain('2 photos');
    expect(el.querySelector('[data-testid="thing-photos-loading"]')).toBeNull();
  });
});
