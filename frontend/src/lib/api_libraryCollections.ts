/**
 * The library's collection routes (`{prefix}/library/...`): albums, smart albums and their
 * rules, keywords, and the trash. Wire models are the generated `contracts/ts/libraryWire.ts`;
 * the timeline reads and the selection writes live in `$lib/api_library`.
 */
import { apiFetch, qs, scoped } from '$lib/api';
import type {
  Album,
  AlbumCreate,
  AlbumPatch,
  AlbumReorderRequest,
  Albums,
  Keyword,
  KeywordCreate,
  KeywordPatch,
  KeywordTree,
  LibraryOpResponse,
  RulePreview,
  RulePreviewRequest,
  RuleSchema,
  SmartAlbum,
  SmartAlbumCandidates,
  SmartAlbumModePatch,
  SmartAlbumPhotosRequest,
  SmartAlbumTakeOut,
  SmartAlbumWrite,
  SmartAlbums,
  TimelinePhotos,
  TrashEmptyRequest,
  TrashEmptyResponse,
  TrashPage,
  TrashRequest,
} from '$contracts/ts/libraryWire';

const id = encodeURIComponent;

/** `GET {L}/albums`: the albums, the served Favourites album among them; `q` keeps the albums whose
 *  title has a word beginning with each typed word. */
export function listAlbums(
  cursor: string | null,
  signal?: AbortSignal,
  q?: string,
): Promise<Albums> {
  return apiFetch<Albums>(
    `${scoped()}/library/albums${qs({ cursor, q: q || null, limit: 200 })}`,
    {},
    signal,
  );
}

/** `GET {L}/albums/{album_id}` */
export function getAlbum(albumId: string, signal?: AbortSignal): Promise<Album> {
  return apiFetch<Album>(`${scoped()}/library/albums/${id(albumId)}`, {}, signal);
}

/** `POST {L}/albums` */
export function createAlbum(body: AlbumCreate): Promise<Album> {
  return apiFetch<Album>(`${scoped()}/library/albums`, {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

/** `PATCH {L}/albums/{album_id}`: 409 when `expected_revision` is behind. */
export function patchAlbum(albumId: string, body: AlbumPatch): Promise<Album> {
  return apiFetch<Album>(`${scoped()}/library/albums/${id(albumId)}`, {
    method: 'PATCH',
    body: JSON.stringify(body),
  });
}

/** `DELETE {L}/albums/{album_id}`: the photos stay in the library. */
export function deleteAlbum(albumId: string): Promise<void> {
  return apiFetch<void>(`${scoped()}/library/albums/${id(albumId)}`, {
    method: 'DELETE',
  });
}

/** `POST {L}/albums/{album_id}/photos`: add a selection to the end of the album (one operation the
 *  library's undo takes back; a photo already in it is left alone). */
export function addToAlbum(
  albumId: string,
  body: TrashRequest,
): Promise<LibraryOpResponse> {
  return apiFetch<LibraryOpResponse>(`${scoped()}/library/albums/${id(albumId)}/photos`, {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

/** `POST {L}/albums/{album_id}/photos/remove`: take a selection out of the album. */
export function removeFromAlbum(
  albumId: string,
  body: TrashRequest,
): Promise<LibraryOpResponse> {
  return apiFetch<LibraryOpResponse>(
    `${scoped()}/library/albums/${id(albumId)}/photos/remove`,
    { method: 'POST', body: JSON.stringify(body) },
  );
}

/** `GET {L}/albums/{album_id}/photos`: the album's photos in the album's own order, a page at a
 *  time. */
export function getAlbumPhotos(
  albumId: string,
  cursor: string | null,
  signal?: AbortSignal,
): Promise<TimelinePhotos> {
  return apiFetch<TimelinePhotos>(
    `${scoped()}/library/albums/${id(albumId)}/photos${qs({ cursor, limit: 200 })}`,
    {},
    signal,
  );
}

/** `POST {L}/albums/{album_id}/photos/reorder`: move photos to just after `after_image_id` (null:
 *  to the front); 409 when `expected_revision` is behind. */
export function reorderAlbum(albumId: string, body: AlbumReorderRequest): Promise<Album> {
  return apiFetch<Album>(`${scoped()}/library/albums/${id(albumId)}/photos/reorder`, {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

/** `GET {L}/smart_albums` */
export function listSmartAlbums(
  cursor: string | null,
  signal?: AbortSignal,
): Promise<SmartAlbums> {
  return apiFetch<SmartAlbums>(
    `${scoped()}/library/smart_albums${qs({ cursor, limit: 200 })}`,
    {},
    signal,
  );
}

/** `GET {L}/smart_albums/{smart_album_id}` */
export function getSmartAlbum(
  smartAlbumId: string,
  signal?: AbortSignal,
): Promise<SmartAlbum> {
  return apiFetch<SmartAlbum>(
    `${scoped()}/library/smart_albums/${id(smartAlbumId)}`,
    {},
    signal,
  );
}

/** `POST {L}/smart_albums`: 422 `rule_invalid` carries the path of the first fault. */
export function createSmartAlbum(body: SmartAlbumWrite): Promise<SmartAlbum> {
  return apiFetch<SmartAlbum>(`${scoped()}/library/smart_albums`, {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

/** `PUT {L}/smart_albums/{smart_album_id}` */
export function saveSmartAlbum(
  smartAlbumId: string,
  body: SmartAlbumWrite,
): Promise<SmartAlbum> {
  return apiFetch<SmartAlbum>(`${scoped()}/library/smart_albums/${id(smartAlbumId)}`, {
    method: 'PUT',
    body: JSON.stringify(body),
  });
}

/** `DELETE {L}/smart_albums/{smart_album_id}`: no undo, the page asks first. */
export function deleteSmartAlbum(smartAlbumId: string): Promise<void> {
  return apiFetch<void>(`${scoped()}/library/smart_albums/${id(smartAlbumId)}`, {
    method: 'DELETE',
  });
}

/** `GET {L}/smart_albums/{smart_album_id}/candidates`: the photos of the entry's window the album
 *  does not hold, paged by the served cursor. */
export function getSmartAlbumCandidates(
  smartAlbumId: string,
  cursor: string | null,
  signal?: AbortSignal,
): Promise<SmartAlbumCandidates> {
  return apiFetch<SmartAlbumCandidates>(
    `${scoped()}/library/smart_albums/${id(smartAlbumId)}/candidates${qs({ cursor })}`,
    {},
    signal,
  );
}

/** `POST {L}/smart_albums/{smart_album_id}/photos`: the person adds these photos. */
export function addToSmartAlbum(
  smartAlbumId: string,
  imageIds: string[],
): Promise<SmartAlbum> {
  const body: SmartAlbumPhotosRequest = { image_ids: imageIds };
  return apiFetch<SmartAlbum>(
    `${scoped()}/library/smart_albums/${id(smartAlbumId)}/photos`,
    {
      method: 'POST',
      body: JSON.stringify(body),
    },
  );
}

/** `POST {L}/smart_albums/{smart_album_id}/photos/remove`: the person takes these photos out.
 *  The answer holds the album and the operation (`op_id`) that undoes the take-out. */
export function removeFromSmartAlbum(
  smartAlbumId: string,
  imageIds: string[],
): Promise<SmartAlbumTakeOut> {
  const body: SmartAlbumPhotosRequest = { image_ids: imageIds };
  return apiFetch<SmartAlbumTakeOut>(
    `${scoped()}/library/smart_albums/${id(smartAlbumId)}/photos/remove`,
    { method: 'POST', body: JSON.stringify(body) },
  );
}

/** `PATCH {L}/smart_albums/{smart_album_id}/mode`: `sync` follows the entry, `add_only` never
 *  takes a photo out. */
export function setSmartAlbumMode(
  smartAlbumId: string,
  mode: string,
): Promise<SmartAlbum> {
  const body: SmartAlbumModePatch = { mode };
  return apiFetch<SmartAlbum>(
    `${scoped()}/library/smart_albums/${id(smartAlbumId)}/mode`,
    {
      method: 'PATCH',
      body: JSON.stringify(body),
    },
  );
}

/** `POST {L}/smart_albums/preview`: the count and first photos of an unsaved rule. */
export function previewRule(
  body: RulePreviewRequest,
  signal?: AbortSignal,
): Promise<RulePreview> {
  return apiFetch<RulePreview>(
    `${scoped()}/library/smart_albums/preview`,
    { method: 'POST', body: JSON.stringify(body) },
    signal,
  );
}

/** `GET {L}/rules/schema`: the fields, their operators and the limits of a rule. */
export function getRuleSchema(signal?: AbortSignal): Promise<RuleSchema> {
  return apiFetch<RuleSchema>(`${scoped()}/library/rules/schema`, {}, signal);
}

/** `GET {L}/keywords`: every keyword with its photo count (descendants included). */
export function listKeywords(
  cursor: string | null,
  signal?: AbortSignal,
): Promise<KeywordTree> {
  return apiFetch<KeywordTree>(
    `${scoped()}/library/keywords${qs({ cursor, limit: 500 })}`,
    {},
    signal,
  );
}

/** `POST {L}/keywords` */
export function createKeyword(body: KeywordCreate): Promise<Keyword> {
  return apiFetch<Keyword>(`${scoped()}/library/keywords`, {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

/** `PATCH {L}/keywords/{keyword_id}`: rename or move. */
export function patchKeyword(keywordId: string, body: KeywordPatch): Promise<Keyword> {
  return apiFetch<Keyword>(`${scoped()}/library/keywords/${id(keywordId)}`, {
    method: 'PATCH',
    body: JSON.stringify(body),
  });
}

/** `DELETE {L}/keywords/{keyword_id}`: 409 `keyword_has_children` when it has children. */
export function deleteKeyword(keywordId: string): Promise<void> {
  return apiFetch<void>(`${scoped()}/library/keywords/${id(keywordId)}`, {
    method: 'DELETE',
  });
}

/** The kinds of the one trash; each has its own list and cursor. */
export type TrashKind = 'photo' | 'video' | 'track';

/** `GET {L}/trash`: one page of trashed photos, videos or GPS tracks with the days left of each
 *  (only the asked kind's list is filled; the page also counts the videos and tracks for the tabs). */
export function listTrash(
  cursor: string | null,
  signal?: AbortSignal,
  kind: TrashKind = 'photo',
): Promise<TrashPage> {
  return apiFetch<TrashPage>(
    `${scoped()}/library/trash${qs({ cursor, limit: 200, kind })}`,
    {},
    signal,
  );
}

/** `POST {L}/photos/restore`: put a selection back in the library. */
export function restorePhotos(body: TrashRequest): Promise<LibraryOpResponse> {
  return apiFetch<LibraryOpResponse>(`${scoped()}/library/photos/restore`, {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

/** `POST {L}/trash/empty`: a dry run answers the counts to show; the real call needs the
 *  count the person saw and starts the job that erases. */
export function emptyTrash(body: TrashEmptyRequest): Promise<TrashEmptyResponse> {
  return apiFetch<TrashEmptyResponse>(`${scoped()}/library/trash/empty`, {
    method: 'POST',
    body: JSON.stringify(body),
  });
}
