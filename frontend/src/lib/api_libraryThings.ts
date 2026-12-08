/**
 * The library's things (`{prefix}/library/meanings/...` and `{prefix}/library/photos/{id}/meanings`):
 * the page of things with their counts, whether they are on, one thing's photos, the things a
 * photo was recognised as, and taking a wrong match away. Wire models are the generated
 * `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, qs, scoped } from '$lib/api';
import type {
  LibraryOpResponse,
  MeaningItem,
  MeaningPage,
  MeaningStatus,
  PhotoMeanings,
  TimelinePhotos,
} from '$contracts/ts/libraryWire';

const id = encodeURIComponent;

/** Things come in pages of this many (`MeaningsQuery.limit`). */
export const THINGS_PAGE_LIMIT = 100;
/** A thing's photos come in pages of this many (`MeaningPhotosQuery.limit`). */
export const THING_PHOTOS_LIMIT = 100;

/** `GET {L}/meanings`: the things with their served counts and group headings. */
export function getThings(
  query: { cursor: string | null },
  signal?: AbortSignal,
): Promise<MeaningPage> {
  return apiFetch<MeaningPage>(
    `${scoped()}/library/meanings${qs({ ...query, limit: THINGS_PAGE_LIMIT })}`,
    {},
    signal,
  );
}

/** `GET {L}/meanings/status`: on or off, with the served sentence that says why. */
export function getThingsStatus(signal?: AbortSignal): Promise<MeaningStatus> {
  return apiFetch<MeaningStatus>(`${scoped()}/library/meanings/status`, {}, signal);
}

/** `GET {L}/meanings/{meaning_id}`: one thing as the page serves it; its label titles its photos. */
export function getThing(thingId: string, signal?: AbortSignal): Promise<MeaningItem> {
  return apiFetch<MeaningItem>(`${scoped()}/library/meanings/${id(thingId)}`, {}, signal);
}

/** `GET {L}/meanings/{meaning_id}/photos`: one thing's photos, paged by the served cursor. */
export function getThingPhotos(
  thingId: string,
  query: { cursor: string | null },
  signal?: AbortSignal,
): Promise<TimelinePhotos> {
  return apiFetch<TimelinePhotos>(
    `${scoped()}/library/meanings/${id(thingId)}/photos${qs({
      ...query,
      limit: THING_PHOTOS_LIMIT,
    })}`,
    {},
    signal,
  );
}

/** `GET {L}/photos/{photo_id}/meanings`: what one photo was recognised as. */
export function getPhotoThings(
  photoId: string,
  signal?: AbortSignal,
): Promise<PhotoMeanings> {
  return apiFetch<PhotoMeanings>(
    `${scoped()}/library/photos/${id(photoId)}/meanings`,
    {},
    signal,
  );
}

/** `DELETE {L}/meanings/{meaning_id}/photos/{photo_id}`: "not this"; answers the operation to
 *  undo (`undoLibraryOperation`). The removal stays after every re-run. */
export function removeThingFromPhoto(
  thingId: string,
  photoId: string,
): Promise<LibraryOpResponse> {
  return apiFetch<LibraryOpResponse>(
    `${scoped()}/library/meanings/${id(thingId)}/photos/${id(photoId)}`,
    { method: 'DELETE' },
  );
}
