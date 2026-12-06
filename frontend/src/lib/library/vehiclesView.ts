/**
 * What the Vehicles screen derives from served rows: the line of facts under a vehicle's cover
 * and the address of its page. The text, counts and dates are served; nothing here reads a plate.
 */
import type { LibraryPath } from '$lib/library/libraryUrl';
import { formatDay } from '$lib/format/date';
import { pluralTotal } from '$lib/format/count';
import type { Vehicle } from '$contracts/ts/libraryWire';
import type { VehicleSort } from '$lib/api_libraryVehicles';

/** "12 photos · last seen Jun 3, 2024"; the date is left out for a vehicle no dated photo shows. */
export function vehicleDetail(v: Pick<Vehicle, 'photo_count' | 'last_seen'>): string {
  const photos = pluralTotal(v.photo_count, false, 'photo');
  return v.last_seen ? `${photos} · last seen ${formatDay(v.last_seen)}` : photos;
}

/** The path of one vehicle's page, from the project root. */
export function vehiclePath(vehicleId: string): LibraryPath {
  return `/library/vehicles/${encodeURIComponent(vehicleId)}`;
}

export const VEHICLE_SORTS: readonly { value: VehicleSort; label: string }[] = [
  { value: 'count', label: 'Most photos' },
  { value: 'last_seen', label: 'Last seen' },
];

/** The sort a Segmented value names; the first when it names none. */
export function sortOf(value: string): VehicleSort {
  return VEHICLE_SORTS.find((s) => s.value === value)?.value ?? VEHICLE_SORTS[0]!.value;
}
