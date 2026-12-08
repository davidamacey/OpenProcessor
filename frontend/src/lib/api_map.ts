/**
 * Map wrappers: whether the project has a map, and its grid cells as GeoJSON. Import from
 * `$lib/api_map` directly; types live in `$lib/types_map`. The workspace routes take the shared
 * item filter (`ItemFilterQuery`); a library's own routes (`{L}/map`, `{L}/map/cells`) read the
 * position after its edits and geotags under the library filter.
 */
import { apiFetch, qs, scoped } from '$lib/api';
import type { ItemFilterQuery } from '$lib/types_itemFilter';
import type {
  MapCellCollection,
  MapMeta,
  MapRouteCollection,
  MapViewQuery,
} from '$lib/types_map';

/** `GET /map`: `available` is false under the `drop` policy or without a stored position. */
export function getMapMeta(signal?: AbortSignal): Promise<MapMeta> {
  return apiFetch<MapMeta>(`${scoped()}/map`, {}, signal);
}

/** `GET /map/cells`: the matching images in grid cells at `zoom`, inside `bbox`
 *  (`west,south,east,north`). 400 on a malformed box. */
export function getMapCells(
  view: MapViewQuery,
  filter: ItemFilterQuery,
  signal?: AbortSignal,
): Promise<MapCellCollection> {
  return apiFetch<MapCellCollection>(
    `${scoped()}/map/cells${qs({ ...filter, zoom: view.zoom, bbox: view.bbox })}`,
    {},
    signal,
  );
}

/** `GET {L}/map`: whether the library has a map (a position and a policy that allows it). */
export function getLibraryMapMeta(signal?: AbortSignal): Promise<MapMeta> {
  return apiFetch<MapMeta>(`${scoped()}/library/map`, {}, signal);
}

/** `GET {L}/map/cells`: the library's photos in grid cells at `zoom`, inside `bbox`
 *  (`west,south,east,north`). 400 on a malformed box. */
export function getLibraryMapCells(
  view: MapViewQuery,
  signal?: AbortSignal,
): Promise<MapCellCollection> {
  return apiFetch<MapCellCollection>(
    `${scoped()}/library/map/cells${qs({ zoom: view.zoom, bbox: view.bbox })}`,
    {},
    signal,
  );
}

/** `GET {L}/map/routes`: the library's GPS tracks as lines and its videos with a track as markers,
 *  inside `bbox` (`west,south,east,north`). 400 on a malformed box. */
export function getLibraryMapRoutes(
  view: MapViewQuery,
  signal?: AbortSignal,
): Promise<MapRouteCollection> {
  return apiFetch<MapRouteCollection>(
    `${scoped()}/library/map/routes${qs({ bbox: view.bbox })}`,
    {},
    signal,
  );
}
