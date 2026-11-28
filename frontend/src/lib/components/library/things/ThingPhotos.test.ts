/**
 * One thing's photo page: its title is the label the server serves for that thing (read with the
 * photos, not carried in the address), and a failed read of the label leaves the plain title.
 */
import { beforeEach, describe, expect, it, vi } from 'vitest';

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

  it('says how many of the thing\'s photos are on screen beside "Show more"', async () => {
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
});
