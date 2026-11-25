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
});
