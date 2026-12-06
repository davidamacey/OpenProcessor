/**
 * The library's vehicles, one per plate text (`{prefix}/library/vehicles`): the page of
 * vehicles with their cover, photo count and last seen, one vehicle, and its photos in timeline
 * order. This is the ONE module that names these routes; the wire models are the generated
 * `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, qs, scoped } from '$lib/api';
import type { Vehicle, VehiclePage, VehiclePhotos } from '$contracts/ts/libraryWire';

const id = encodeURIComponent;

export type VehicleSort = 'count' | 'last_seen';
/** How the plate typed matches: the whole plate, a part of it, or with up to two wrong characters. */
export type VehicleMatch = 'exact' | 'fragment' | 'fuzzy';

/** Vehicles come in pages of this many. */
export const VEHICLES_PAGE_LIMIT = 100;
/** A vehicle's photos come in pages of this many. */
export const VEHICLE_PHOTOS_LIMIT = 100;

/** `GET {L}/vehicles`: the vehicles, narrowed by the plate text typed (the library's own plate
 *  search; `ABC-123` is `ABC123`) and sorted. 400 `identity_text_off` while reading is off. */
export function getVehicles(
  query: { cursor: string | null; q: string; match: VehicleMatch; sort: VehicleSort },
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

/** `GET {L}/vehicles/{vehicle_id}`: one vehicle as the page serves it; its text titles its photos. */
export function getVehicle(vehicleId: string, signal?: AbortSignal): Promise<Vehicle> {
  return apiFetch<Vehicle>(`${scoped()}/library/vehicles/${id(vehicleId)}`, {}, signal);
}

/** `GET {L}/vehicles/{vehicle_id}/photos`: the photos of one vehicle in timeline order, each with
 *  the reading of the plate in it. */
export function getVehiclePhotos(
  vehicleId: string,
  query: { cursor: string | null },
  signal?: AbortSignal,
): Promise<VehiclePhotos> {
  return apiFetch<VehiclePhotos>(
    `${scoped()}/library/vehicles/${id(vehicleId)}/photos${qs({
      ...query,
      limit: VEHICLE_PHOTOS_LIMIT,
    })}`,
    {},
    signal,
  );
}
