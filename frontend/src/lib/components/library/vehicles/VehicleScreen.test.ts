/** One vehicle's page: the plate, the served counts and clearness word, the tabs from the address (the map and nearby off without a position), and a failure with a retry. */
import { beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import type { Vehicle } from '$contracts/ts/libraryWire';
import { plateTextWords } from '$lib/plateText/wordsStore.svelte';
import { WORDS_FIXTURE } from '$lib/plateText/wordsFixture';
import { mountUi } from '$lib/test/mountUi';
import VehicleScreen from './VehicleScreen.svelte';

const api = vi.hoisted(() => ({ getVehicle: vi.fn() }));
vi.mock('$lib/api_libraryVehicles', async (original) => ({
  ...(await original<object>()),
  ...api,
}));
vi.mock('$lib/api_plateText', () => ({
  getPlateTextWords: () => Promise.resolve(WORDS_FIXTURE),
}));
const address = vi.hoisted(() => ({
  url: new URL('http://x/p/default/library/vehicles/v1'),
}));
vi.mock('$app/state', () => ({
  page: {
    get url() {
      return address.url;
    },
  },
}));
// The tabs are the page's; each one's own screen has its own tests.
vi.mock('./VehicleTimeline.svelte', async () => ({
  default: (await import('./Probe.test.svelte')).default,
}));
vi.mock('./VehicleMap.svelte', async () => ({
  default: (await import('./Probe.test.svelte')).default,
}));
vi.mock('./VehicleTogether.svelte', async () => ({
  default: (await import('./Probe.test.svelte')).default,
}));
vi.mock('./VehicleNearby.svelte', async () => ({
  default: (await import('./Probe.test.svelte')).default,
}));

beforeAll(() => plateTextWords.ensure());

const vehicle = (over: Partial<Vehicle> = {}): Vehicle => ({
  redact: [],
  redact_pending: false,
  vehicle_id: 'v1',
  text: 'AB-123-CD',
  sighting_count: 14,
  photo_count: 12,
  video_count: 2,
  first_seen: '2023-01-15',
  last_seen: '2024-06-03',
  clearness: 'confident',
  has_places: true,
  cover_kind: 'photo',
  cover_image_id: 'c1',
  cover_thumbnail_url: '/x',
  ...over,
});
const tab = (el: HTMLElement, id: string) =>
  el.querySelector<HTMLElement>(`[data-tab="${id}"]`);

beforeEach(() => {
  api.getVehicle.mockReset();
  address.url = new URL('http://x/p/default/library/vehicles/v1');
});

describe('VehicleScreen', () => {
  it('titles the page with the plate and says the served counts and the clearness word', async () => {
    api.getVehicle.mockResolvedValue(vehicle());
    const el = mountUi(VehicleScreen, { vehicleId: 'v1' });
    await vi.waitFor(() => expect(el.querySelector('h1')!.textContent).toBe('AB-123-CD'));
    expect(el.textContent).toContain('12 photos, 2 videos');
    expect(el.querySelector('[data-testid="vehicle-clearness"]')!.textContent).toContain(
      'Clearly read',
    );
    expect(
      el.querySelector('[data-testid="page-back"]')!.getAttribute('aria-label'),
    ).toBe('Back to Vehicles');
  });

  it('shows the sightings first and the tab the address names', async () => {
    api.getVehicle.mockResolvedValue(vehicle());
    const first = mountUi(VehicleScreen, { vehicleId: 'v1' });
    await vi.waitFor(() => expect(tab(first, 'sightings')).not.toBeNull());
    expect(tab(first, 'sightings')!.getAttribute('aria-current')).toBe('page');
    address.url = new URL('http://x/p/default/library/vehicles/v1?tab=together');
    const second = mountUi(VehicleScreen, { vehicleId: 'v1' });
    await vi.waitFor(() => expect(tab(second, 'together')).not.toBeNull());
    expect(tab(second, 'together')!.getAttribute('aria-current')).toBe('page');
  });

  it('switches the map and nearby tabs off for a vehicle with no position and shows the sightings for them', async () => {
    api.getVehicle.mockResolvedValue(vehicle({ has_places: false }));
    address.url = new URL('http://x/p/default/library/vehicles/v1?tab=map');
    const el = mountUi(VehicleScreen, { vehicleId: 'v1' });
    await vi.waitFor(() => expect(tab(el, 'map')).not.toBeNull());
    expect(tab(el, 'map')!.getAttribute('aria-disabled')).toBe('true');
    expect(tab(el, 'nearby')!.getAttribute('aria-disabled')).toBe('true');
    expect(tab(el, 'together')!.getAttribute('aria-disabled')).toBeNull();
    expect(tab(el, 'sightings')!.getAttribute('aria-current')).toBe('page');
  });

  it('shows a failure with a retry that reads the vehicle again', async () => {
    api.getVehicle.mockRejectedValueOnce(new Error('boom'));
    const el = mountUi(VehicleScreen, { vehicleId: 'v1' });
    await vi.waitFor(() => expect(el.textContent).toContain('This vehicle did not load'));
    api.getVehicle.mockResolvedValue(vehicle());
    [...el.querySelectorAll('button')]
      .find((b) => /try again|retry/i.test(b.textContent ?? ''))!
      .click();
    await vi.waitFor(() => expect(el.querySelector('h1')!.textContent).toBe('AB-123-CD'));
  });
});
