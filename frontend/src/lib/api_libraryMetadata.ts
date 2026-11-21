/**
 * The library's photo and metadata routes (`{prefix}/library/...`): one photo with where each
 * value came from, its place in a served context (the arrows' neighbours), and the metadata
 * edits (time, place, title, caption, keywords), each with a dry run that answers what it
 * would change. Wire models are the generated `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, qs, scoped } from '$lib/api';
import type {
  MediaMetadata,
  NeighboursQuery,
  PhotoDetail,
  PhotoNeighbours,
} from '$contracts/ts/libraryWire';

/** `GET {L}/photos/{image_id}`: one photo with its effective values and their sources. */
export function getPhotoDetail(
  imageId: string,
  signal?: AbortSignal,
): Promise<PhotoDetail> {
  return apiFetch<PhotoDetail>(
    `${scoped()}/library/photos/${encodeURIComponent(imageId)}`,
    {},
    signal,
  );
}

/** `GET {L}/photos/{image_id}/neighbours`: the photos before and after in a served context
 *  (the timeline, an album, a search), and where this one sits in it. */
export function getPhotoNeighbours(
  imageId: string,
  query: NeighboursQuery,
  signal?: AbortSignal,
): Promise<PhotoNeighbours> {
  return apiFetch<PhotoNeighbours>(
    `${scoped()}/library/photos/${encodeURIComponent(imageId)}/neighbours${qs({ ...query })}`,
    {},
    signal,
  );
}

/** `GET {L}/media/{media_id}/metadata`: what the file says beside what is served, the edits
 *  that made the difference and where the keywords came from. */
export function getMediaMetadata(
  mediaId: string,
  signal?: AbortSignal,
): Promise<MediaMetadata> {
  return apiFetch<MediaMetadata>(
    `${scoped()}/library/media/${encodeURIComponent(mediaId)}/metadata`,
    {},
    signal,
  );
}

/** The 360 px thumbnail of a photo from its id (the neighbours are served as ids only). */
export function photoThumbnailUrl(imageId: string): string {
  return `${scoped()}/images/${encodeURIComponent(imageId)}/thumbnail`;
}
