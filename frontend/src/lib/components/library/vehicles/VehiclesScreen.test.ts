/** The Vehicles list: plate order without a search, only the sorts the page serves, the served sentence of a refused search, and the served words on each card. */
import { beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import type { Vehicle, VehiclePage } from '$contracts/ts/libraryWire';
import { ApiError } from '$lib/api_errors';
import { plateTextWords } from '$lib/plateText/wordsStore.svelte';
import { WORDS_FIXTURE } from '$lib/plateText/wordsFixture';
import { laidOut, settle } from '$lib/test/layout';
import { mountUi } from '$lib/test/mountUi';
import VehiclesScreen from './VehiclesScreen.svelte';

const api = vi.hoisted(() => ({ getVehicles: vi.fn() }));
vi.mock('$lib/api_libraryVehicles', async (original) => ({
  ...(await original<object>()),
  ...api,
}));
vi.mock('$lib/api_plateText', () => ({
  getPlateTextWords: () => Promise.resolve(WORDS_FIXTURE),
}));

laidOut();
beforeAll(() => plateTextWords.ensure());

const vehicle = (over: Partial<Vehicle> = {}): Vehicle => ({
  redact: [],
  redact_pending: false,
  vehicle_id: 'AB123CD',
  text: 'AB-123-CD',
  sighting_count: 14,
  photo_count: 12,
  video_count: 2,
  first_seen: '2023-01-15',
  last_seen: '2024-06-03',
  clearness: 'both_readers',
  has_places: true,
  cover_kind: 'video',
  cover_image_id: 'c1',
  cover_thumbnail_url: '/curation/projects/holiday/images/c1/thumbnail',
  ...over,
});
/** The server's own words for its sorts; they differ from any a screen would write. */
const SORT_WORDS: Record<string, string> = {
  plate: 'By plate',
  count: 'Busiest first',
  closest: 'Nearest plate',
};
const page = (sorts: string[], ...vehicles: Vehicle[]): VehiclePage => ({
  vehicles,
  sort_options: sorts.map((id) => ({ id, label: SORT_WORDS[id]! })),
  next_cursor: null,
});
const sortsShown = (el: HTMLElement) =>
  [...el.querySelectorAll('[role="radio"]')].map((r) => r.textContent!.trim());
const search = async (el: HTMLElement, text: string) => {
  const box = el.querySelector<HTMLInputElement>('[data-testid="vehicles-search"]')!;
  box.value = text;
  box.dispatchEvent(new Event('input', { bubbles: true }));
  el.querySelector<HTMLButtonElement>('[data-testid="vehicles-find"]')!.click();
};

beforeEach(() => api.getVehicles.mockReset());

describe('VehiclesScreen', () => {
  it('lists in the served plate order, with no sort control while only that order is served', async () => {
    api.getVehicles.mockResolvedValue(page(['plate'], vehicle()));
    const el = mountUi(VehiclesScreen);
    await vi.waitFor(() => expect(api.getVehicles).toHaveBeenCalled());
    await settle();
    expect(api.getVehicles.mock.calls[0]![0]).toMatchObject({ q: '', sort: null });
    expect(el.querySelectorAll('[data-testid="vehicle-card"]').length).toBe(1);
    expect(sortsShown(el)).toEqual([]);
  });

  it('puts the photos, the videos, the served clearness word and the places on the card', async () => {
    api.getVehicles.mockResolvedValue(page(['plate'], vehicle()));
    const el = mountUi(VehiclesScreen);
    await vi.waitFor(() => expect(api.getVehicles).toHaveBeenCalled());
    await settle();
    const card = el.querySelector('[data-testid="vehicle-card"]')!;
    expect(card.textContent).toContain('12 photos, 2 videos');
    expect(
      card.querySelector('[data-testid="vehicle-card-clearness"]')!.textContent,
    ).toContain('Both readers match');
    expect(card.textContent).toContain('Has places');
    expect(card.textContent).toContain('Video');
  });

  it('offers exactly the sorts the page serves for a search and asks for the one picked', async () => {
    api.getVehicles.mockResolvedValue(page(['plate'], vehicle()));
    const el = mountUi(VehiclesScreen);
    await vi.waitFor(() => expect(api.getVehicles).toHaveBeenCalledTimes(1));
    api.getVehicles.mockResolvedValue(
      page(
        ['plate', 'count', 'closest'],
        vehicle(),
        vehicle({ vehicle_id: 'X', text: 'AB-123-CE' }),
      ),
    );
    await search(el, 'ab123cd');
    await vi.waitFor(() =>
      expect(sortsShown(el)).toEqual(['By plate', 'Busiest first', 'Nearest plate']),
    );
    expect(api.getVehicles.mock.calls[1]![0]).toMatchObject({ q: 'ab123cd', sort: null });
    [...el.querySelectorAll<HTMLElement>('[role="radio"]')]
      .find((r) => r.textContent!.includes('Nearest'))!
      .click();
    await vi.waitFor(() => expect(api.getVehicles).toHaveBeenCalledTimes(3));
    expect(api.getVehicles.mock.calls[2]![0]).toMatchObject({ sort: 'closest' });
  });

  it('shows the served sentence of a refused search and keeps the search box', async () => {
    api.getVehicles.mockResolvedValue(page(['plate'], vehicle()));
    const el = mountUi(VehiclesScreen);
    await vi.waitFor(() => expect(api.getVehicles).toHaveBeenCalledTimes(1));
    const sentence = 'That search names more than 200 plates: type more of the plate.';
    api.getVehicles.mockRejectedValueOnce(
      new ApiError(400, '/x', {
        detail: { error: 'plate_text_too_many', message: sentence },
      }),
    );
    await search(el, 'a');
    await vi.waitFor(() => expect(el.textContent).toContain(sentence));
    expect(el.textContent).not.toContain('did not load');
    expect(el.querySelector('[data-testid="vehicles-search"]')).not.toBeNull();
  });
});
