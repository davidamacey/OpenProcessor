/**
 * The library's vehicles, one per plate text (`{prefix}/library/vehicles`): the page of
 * vehicles with their cover, sightings and last seen, one vehicle, and what is seen of it: its
 * sightings in photos and videos, where it was seen, the plates seen together with it and the
 * plates seen near its places. This is the ONE module that names these routes; the wire models
 * are the generated `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, qs, scoped } from '$lib/api';
import type {
  Vehicle,
  VehicleMap,
  VehicleNearby,
  VehiclePage,
  VehicleSightings,
  VehicleTogether,
} from '$contracts/ts/libraryWire';

const id = encodeURIComponent;

/** The sorts the server knows; a list serves the ones it allows (`VehiclePage.sorts`). */
export type VehicleSort =
  'plate' | 'count' | 'last_seen' | 'first_seen' | 'confidence' | 'closest';
/** How the plate typed matches: the whole plate, a part of it, or with up to two wrong characters. */
export type VehicleMatch = 'exact' | 'fragment' | 'fuzzy';
export type SightingOrder = 'newest' | 'oldest';

/** Vehicles come in pages of this many. */
export const VEHICLES_PAGE_LIMIT = 100;
/** A vehicle's sightings, and the plates beside it, come in pages of this many. */
export const VEHICLE_PAGE_LIMIT = 100;

/** `GET {L}/vehicles`: the vehicles, narrowed by the plate text typed (the library's own plate
 *  search; `ABC-123` is `ABC123`, and a letter that looks like a digit finds both) and sorted.
 *  Without a search only the plate order is served; `sort: null` asks for the served default,
 *  and a sort is one the page's `sorts` named.
 *  400 `plate_text_off` while reading is off. */
export function getVehicles(
  query: {
    cursor: string | null;
    q: string;
    match: VehicleMatch;
    sort: string | null;
  },
  signal?: AbortSignal,
): Promise<VehiclePage> {
  return apiFetch<VehiclePage>(
    `${scoped()}/library/vehicles${qs({
      cursor: query.cursor,
      q: query.q === '' ? null : query.q,
      match: query.q === '' ? null : query.match,
      sort: query.sort,
      limit: VEHICLES_PAGE_LIMIT,
    })}`,
    {},
    signal,
  );
}

/** `GET {L}/vehicles/{vehicle_id}`: one vehicle as the page serves it; its text titles its page. */
export function getVehicle(vehicleId: string, signal?: AbortSignal): Promise<Vehicle> {
  return apiFetch<Vehicle>(`${scoped()}/library/vehicles/${id(vehicleId)}`, {}, signal);
}

/** `GET {L}/vehicles/{vehicle_id}/sightings`: the times the plate was read, in photos and
 *  videos, newest or oldest first. `from` and `to` are UTC times; a plate read over 20,000
 *  times is refused (400 `vehicle_too_many_sightings`) until they narrow it. */
export function getVehicleSightings(
  vehicleId: string,
  query: {
    cursor: string | null;
    order: SightingOrder;
    from: string | null;
    to: string | null;
  },
  signal?: AbortSignal,
): Promise<VehicleSightings> {
  return apiFetch<VehicleSightings>(
    `${scoped()}/library/vehicles/${id(vehicleId)}/sightings${qs({
      ...query,
      limit: VEHICLE_PAGE_LIMIT,
    })}`,
    {},
    signal,
  );
}

/** `GET {L}/vehicles/{vehicle_id}/map`: the positioned sightings as drives; empty with the
 *  server's sentence while positions are not served. */
export function getVehicleMap(
  vehicleId: string,
  signal?: AbortSignal,
): Promise<VehicleMap> {
  return apiFetch<VehicleMap>(
    `${scoped()}/library/vehicles/${id(vehicleId)}/map`,
    {},
    signal,
  );
}

/** `GET {L}/vehicles/{vehicle_id}/together`: the plates read in the same photo, or in the
 *  same video within `window_s` seconds. */
export function getVehicleTogether(
  vehicleId: string,
  query: { cursor: string | null; window_s: number },
  signal?: AbortSignal,
): Promise<VehicleTogether> {
  return apiFetch<VehicleTogether>(
    `${scoped()}/library/vehicles/${id(vehicleId)}/together${qs({
      ...query,
      limit: VEHICLE_PAGE_LIMIT,
    })}`,
    {},
    signal,
  );
}

/** `GET {L}/vehicles/{vehicle_id}/nearby`: the plates read within `radius_m` metres of the
 *  vehicle's latest places. */
export function getVehicleNearby(
  vehicleId: string,
  query: { cursor: string | null; radius_m: number },
  signal?: AbortSignal,
): Promise<VehicleNearby> {
  return apiFetch<VehicleNearby>(
    `${scoped()}/library/vehicles/${id(vehicleId)}/nearby${qs({
      ...query,
      limit: VEHICLE_PAGE_LIMIT,
    })}`,
    {},
    signal,
  );
}
