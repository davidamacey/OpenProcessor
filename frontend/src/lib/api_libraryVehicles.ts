/**
 * The library's vehicles, one per plate text (`{prefix}/library/vehicles`): the page of
 * vehicles with their cover, photo count and last seen, one vehicle, and its photos in timeline
 * order. This is the ONE module that names these routes.
 *
 * Re-point at merge: lane c-p18l2a has not published these routes yet. The shapes below are the
 * contract the plate-text plan asks for (a cursor page like `MeaningPage`, a photo page like
 * `TimelinePhotos`); when the generated `contracts/ts/libraryWire.ts` holds the real models,
 * delete `VehicleItem` and `VehiclePage` here and import them from the contract.
 */
import { apiFetch, qs, scoped } from '$lib/api';
import type { TimelinePhotos } from '$contracts/ts/libraryWire';

const id = encodeURIComponent;

export interface VehicleItem {
  vehicle_id: string;
  /** The plate text as read, never markup. */
  text: string;
  count: number;
  count_capped: boolean;
  /** When the newest photo of the vehicle was taken; null when no photo has a date. */
  last_seen: string | null;
  cover_url: string;
}

export interface VehiclePage {
  items: VehicleItem[];
  next_cursor: string | null;
}

export type VehicleSort = 'count' | 'last_seen';

/** Vehicles come in pages of this many. */
export const VEHICLES_PAGE_LIMIT = 100;
/** A vehicle's photos come in pages of this many. */
export const VEHICLE_PHOTOS_LIMIT = 100;

/** `GET {L}/vehicles`: the vehicles, narrowed by the plate text typed (the library's own fuzzy
 *  search: a fragment, one or two wrong characters, `ABC-123` is `ABC123`) and sorted. */
export function getVehicles(
  query: { cursor: string | null; q: string; sort: VehicleSort },
  signal?: AbortSignal,
): Promise<VehiclePage> {
  return apiFetch<VehiclePage>(
    `${scoped()}/library/vehicles${qs({
      cursor: query.cursor,
      q: query.q === '' ? null : query.q,
      sort: query.sort,
      limit: VEHICLES_PAGE_LIMIT,
    })}`,
    {},
    signal,
  );
}

/** `GET {L}/vehicles/{vehicle_id}`: one vehicle as the page serves it; its text titles its photos. */
export function getVehicle(
  vehicleId: string,
  signal?: AbortSignal,
): Promise<VehicleItem> {
  return apiFetch<VehicleItem>(
    `${scoped()}/library/vehicles/${id(vehicleId)}`,
    {},
    signal,
  );
}

/** `GET {L}/vehicles/{vehicle_id}/photos`: the photos of one vehicle in timeline order. */
export function getVehiclePhotos(
  vehicleId: string,
  query: { cursor: string | null },
  signal?: AbortSignal,
): Promise<TimelinePhotos> {
  return apiFetch<TimelinePhotos>(
    `${scoped()}/library/vehicles/${id(vehicleId)}/photos${qs({
      ...query,
      limit: VEHICLE_PHOTOS_LIMIT,
    })}`,
    {},
    signal,
  );
}
