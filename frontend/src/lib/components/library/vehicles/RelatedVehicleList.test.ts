/** The plates seen together with a vehicle and near its places: served counts as the line under each plate, a link to that vehicle, the window and the radius re-read the list, and an empty list says why. */
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { laidOut, settle } from '$lib/test/layout';
import { mountUi } from '$lib/test/mountUi';
import VehicleNearby from './VehicleNearby.svelte';
import VehicleTogether from './VehicleTogether.svelte';

const api = vi.hoisted(() => ({
  getVehicleTogether: vi.fn(),
  getVehicleNearby: vi.fn(),
}));
vi.mock('$lib/api_libraryVehicles', () => api);

laidOut();

const together = (
  ...vehicles: {
    vehicle_id: string;
    text: string;
    together_count: number;
    last_together: string | null;
  }[]
) => ({
  vehicle_id: 'v1',
  vehicles,
  next_cursor: null,
});
const near = (
  ...vehicles: {
    vehicle_id: string;
    text: string;
    shared_places: number;
    nearest_m: number;
  }[]
) => ({
  vehicle_id: 'v1',
  vehicles,
  next_cursor: null,
});
const rows = (el: HTMLElement) => [
  ...el.querySelectorAll<HTMLAnchorElement>('[data-testid="related-vehicle"]'),
];
const choose = (select: HTMLSelectElement, value: string) => {
  select.value = value;
  select.dispatchEvent(new Event('change', { bubbles: true }));
};

beforeEach(() => {
  api.getVehicleTogether.mockReset();
  api.getVehicleNearby.mockReset();
});

describe('VehicleTogether', () => {
  it('lists the plates read with this one, each a link to its vehicle with the served counts', async () => {
    api.getVehicleTogether.mockResolvedValue(
      together(
        {
          vehicle_id: 'XY987ZW',
          text: 'XY-987-ZW',
          together_count: 3,
          last_together: '2024-03-02T08:10:00',
        },
        { vehicle_id: 'KL1', text: 'KL 1', together_count: 1, last_together: null },
      ),
    );
    const el = mountUi(VehicleTogether, { vehicleId: 'v1' });
    await vi.waitFor(() => expect(api.getVehicleTogether).toHaveBeenCalled());
    await settle();
    const [a, b] = rows(el);
    expect(a!.textContent).toContain('XY-987-ZW');
    expect(a!.textContent).toContain('3 times · last Mar 2, 2024');
    expect(a!.getAttribute('href')).toContain('/library/vehicles/XY987ZW');
    expect(b!.textContent).toContain('1 time');
    expect(b!.textContent).not.toContain('last');
    expect(api.getVehicleTogether.mock.calls[0]![1]).toMatchObject({
      cursor: null,
      window_s: 60,
    });
  });

  it('reads the list again for another window', async () => {
    api.getVehicleTogether.mockResolvedValue(together());
    const el = mountUi(VehicleTogether, { vehicleId: 'v1' });
    await vi.waitFor(() => expect(api.getVehicleTogether).toHaveBeenCalledTimes(1));
    choose(el.querySelector('[data-testid="vehicle-together-window"]')!, '600');
    await vi.waitFor(() => expect(api.getVehicleTogether).toHaveBeenCalledTimes(2));
    expect(api.getVehicleTogether.mock.calls[1]![1]).toMatchObject({ window_s: 600 });
  });

  it('says why the list is empty', async () => {
    api.getVehicleTogether.mockResolvedValue(together());
    const el = mountUi(VehicleTogether, { vehicleId: 'v1' });
    await vi.waitFor(() =>
      expect(el.textContent).toContain('No other plate was read with this one'),
    );
  });
});

describe('VehicleNearby', () => {
  it('lists the plates read near the places with the served places and distance', async () => {
    api.getVehicleNearby.mockResolvedValue(
      near({
        vehicle_id: 'XY987ZW',
        text: 'XY-987-ZW',
        shared_places: 2,
        nearest_m: 1350,
      }),
    );
    const el = mountUi(VehicleNearby, { vehicleId: 'v1' });
    await vi.waitFor(() => expect(api.getVehicleNearby).toHaveBeenCalled());
    await settle();
    expect(rows(el)[0]!.textContent).toContain('2 places · as close as 1,350 m');
    expect(api.getVehicleNearby.mock.calls[0]![1]).toMatchObject({ radius_m: 100 });
  });

  it('reads the list again for another radius', async () => {
    api.getVehicleNearby.mockResolvedValue(near());
    const el = mountUi(VehicleNearby, { vehicleId: 'v1' });
    await vi.waitFor(() => expect(api.getVehicleNearby).toHaveBeenCalledTimes(1));
    choose(el.querySelector('[data-testid="vehicle-nearby-radius"]')!, '2000');
    await vi.waitFor(() => expect(api.getVehicleNearby).toHaveBeenCalledTimes(2));
    expect(api.getVehicleNearby.mock.calls[1]![1]).toMatchObject({ radius_m: 2000 });
  });
});
