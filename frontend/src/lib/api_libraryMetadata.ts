/**
 * The library's photo and metadata routes (`{prefix}/library/...`): one photo with where each
 * value came from, its place in a served context (the arrows' neighbours), and the metadata
 * edits (time, place, title, caption, keywords), each with a dry run that answers what it
 * would change. Wire models are the generated `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, qs, scoped } from '$lib/api';
import type {
  CaptureTimeRequest,
  GeotagRequest,
  KeywordsRequest,
  KeywordTree,
  LocationRequest,
  MediaMetadata,
  MetadataOpResponse,
  NeighboursQuery,
  PhotoDetail,
  PhotoNeighbours,
  TextRequest,
  Tracks,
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

/** The headers and body of a JSON write; the call names its own method. */
function json(body: unknown): Pick<RequestInit, 'headers' | 'body'> {
  return { headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) };
}

/** `POST {L}/media/capture_time`: shift the time, set the UTC offset, or set the time. With
 *  `dry_run` the answer is what it would change; otherwise the recorded operation (undo it). */
export function postCaptureTime(body: CaptureTimeRequest): Promise<MetadataOpResponse> {
  return apiFetch<MetadataOpResponse>(`${scoped()}/library/media/capture_time`, {
    method: 'POST',
    ...json(body),
  });
}

/** `POST {L}/media/location`: set the position of the selected photos. */
export function postLocation(body: LocationRequest): Promise<MetadataOpResponse> {
  return apiFetch<MetadataOpResponse>(`${scoped()}/library/media/location`, {
    method: 'POST',
    ...json(body),
  });
}

/** `POST {L}/media/text`: set or clear the title and the caption (an empty string clears). */
export function postText(body: TextRequest): Promise<MetadataOpResponse> {
  return apiFetch<MetadataOpResponse>(`${scoped()}/library/media/text`, {
    method: 'POST',
    ...json(body),
  });
}

/** `POST {L}/media/keywords`: add and remove keyword paths such as `Travel/Portugal`. */
export function postKeywords(body: KeywordsRequest): Promise<MetadataOpResponse> {
  return apiFetch<MetadataOpResponse>(`${scoped()}/library/media/keywords`, {
    method: 'POST',
    ...json(body),
  });
}

/** `GET {L}/keywords`: the library's keywords, for suggestions while typing one. */
export function getKeywords(signal?: AbortSignal): Promise<KeywordTree> {
  return apiFetch<KeywordTree>(`${scoped()}/library/keywords`, {}, signal);
}

/** `GET {L}/tracks`: the GPS tracks of the library (GPX files found or uploaded). */
export function getTracks(signal?: AbortSignal): Promise<Tracks> {
  return apiFetch<Tracks>(`${scoped()}/library/tracks`, {}, signal);
}

/** `POST {L}/tracks/gpx`: upload GPX files; the answer is the tracks they made. */
export function uploadGpx(files: readonly File[]): Promise<Tracks> {
  const body = new FormData();
  for (const f of files) body.append('files', f, f.name);
  return apiFetch<Tracks>(`${scoped()}/library/tracks/gpx`, { method: 'POST', body });
}

/** `POST {L}/tracks/{track_id}/geotag`: place photos that have no position from a track. */
export function postGeotag(
  trackId: string,
  body: GeotagRequest,
): Promise<MetadataOpResponse> {
  return apiFetch<MetadataOpResponse>(
    `${scoped()}/library/tracks/${encodeURIComponent(trackId)}/geotag`,
    { method: 'POST', ...json(body) },
  );
}

/** The 360 px thumbnail of a photo from its id (the neighbours are served as ids only). */
export function photoThumbnailUrl(imageId: string): string {
  return `${scoped()}/images/${encodeURIComponent(imageId)}/thumbnail`;
}
