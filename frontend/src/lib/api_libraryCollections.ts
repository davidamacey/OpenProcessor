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
  SmartAlbumWrite,
  SmartAlbums,
  TrashEmptyRequest,
  TrashEmptyResponse,
  TrashPage,
  TrashRequest,
} from '$contracts/ts/libraryWire';

const JSON_HEADERS = { 'content-type': 'application/json' };

function send<T>(path: string, method: string, body?: unknown): Promise<T> {
  return apiFetch<T>(`${scoped()}/library${path}`, {
    method,
    ...(body === undefined ? {} : { headers: JSON_HEADERS, body: JSON.stringify(body) }),
  });
}

function read<T>(path: string, signal?: AbortSignal): Promise<T> {
  return apiFetch<T>(`${scoped()}/library${path}`, {}, signal);
}

const id = encodeURIComponent;

/** `GET {L}/albums`: the albums, the served Favourites album among them. */
export function listAlbums(cursor: string | null, signal?: AbortSignal): Promise<Albums> {
  return read<Albums>(`/albums${qs({ cursor, limit: 200 })}`, signal);
}

/** `GET {L}/albums/{album_id}` */
export function getAlbum(albumId: string, signal?: AbortSignal): Promise<Album> {
  return read<Album>(`/albums/${id(albumId)}`, signal);
}

/** `POST {L}/albums` */
export function createAlbum(body: AlbumCreate): Promise<Album> {
  return send<Album>('/albums', 'POST', body);
}

/** `PATCH {L}/albums/{album_id}`: 409 when `expected_revision` is behind. */
export function patchAlbum(albumId: string, body: AlbumPatch): Promise<Album> {
  return send<Album>(`/albums/${id(albumId)}`, 'PATCH', body);
}

/** `DELETE {L}/albums/{album_id}`: the photos stay in the library. */
export function deleteAlbum(albumId: string): Promise<void> {
  return send<void>(`/albums/${id(albumId)}`, 'DELETE');
}

/** `POST {L}/albums/{album_id}/photos/remove`: take a selection out of the album. */
export function removeFromAlbum(
  albumId: string,
  body: TrashRequest,
): Promise<LibraryOpResponse> {
  return send<LibraryOpResponse>(`/albums/${id(albumId)}/photos/remove`, 'POST', body);
}

/** `GET {L}/smart_albums` */
export function listSmartAlbums(
  cursor: string | null,
  signal?: AbortSignal,
): Promise<SmartAlbums> {
  return read<SmartAlbums>(`/smart_albums${qs({ cursor, limit: 200 })}`, signal);
}

/** `GET {L}/smart_albums/{smart_album_id}` */
export function getSmartAlbum(
  smartAlbumId: string,
  signal?: AbortSignal,
): Promise<SmartAlbum> {
  return read<SmartAlbum>(`/smart_albums/${id(smartAlbumId)}`, signal);
}

/** `POST {L}/smart_albums`: 422 `rule_invalid` carries the path of the first fault. */
export function createSmartAlbum(body: SmartAlbumWrite): Promise<SmartAlbum> {
  return send<SmartAlbum>('/smart_albums', 'POST', body);
}

/** `PUT {L}/smart_albums/{smart_album_id}` */
export function saveSmartAlbum(
  smartAlbumId: string,
  body: SmartAlbumWrite,
): Promise<SmartAlbum> {
  return send<SmartAlbum>(`/smart_albums/${id(smartAlbumId)}`, 'PUT', body);
}

/** `DELETE {L}/smart_albums/{smart_album_id}`: no undo, the page asks first. */
export function deleteSmartAlbum(smartAlbumId: string): Promise<void> {
  return send<void>(`/smart_albums/${id(smartAlbumId)}`, 'DELETE');
}

/** `POST {L}/smart_albums/preview`: the count and first photos of an unsaved rule. */
export function previewRule(
  body: RulePreviewRequest,
  signal?: AbortSignal,
): Promise<RulePreview> {
  return apiFetch<RulePreview>(
    `${scoped()}/library/smart_albums/preview`,
    { method: 'POST', headers: JSON_HEADERS, body: JSON.stringify(body) },
    signal,
  );
}

/** `GET {L}/rules/schema`: the fields, their operators and the limits of a rule. */
export function getRuleSchema(signal?: AbortSignal): Promise<RuleSchema> {
  return read<RuleSchema>('/rules/schema', signal);
}

/** `GET {L}/keywords`: every keyword with its photo count (descendants included). */
export function listKeywords(
  cursor: string | null,
  signal?: AbortSignal,
): Promise<KeywordTree> {
  return read<KeywordTree>(`/keywords${qs({ cursor, limit: 500 })}`, signal);
}

/** `POST {L}/keywords` */
export function createKeyword(body: KeywordCreate): Promise<Keyword> {
  return send<Keyword>('/keywords', 'POST', body);
}

/** `PATCH {L}/keywords/{keyword_id}`: rename or move. */
export function patchKeyword(keywordId: string, body: KeywordPatch): Promise<Keyword> {
  return send<Keyword>(`/keywords/${id(keywordId)}`, 'PATCH', body);
}

/** `DELETE {L}/keywords/{keyword_id}`: 409 `keyword_has_children` when it has children. */
export function deleteKeyword(keywordId: string): Promise<void> {
  return send<void>(`/keywords/${id(keywordId)}`, 'DELETE');
}

/** `GET {L}/trash`: one page of trashed photos with the days left of each. */
export function listTrash(
  cursor: string | null,
  signal?: AbortSignal,
): Promise<TrashPage> {
  return read<TrashPage>(`/trash${qs({ cursor, limit: 200 })}`, signal);
}

/** `POST {L}/photos/restore`: put a selection back in the library. */
export function restorePhotos(body: TrashRequest): Promise<LibraryOpResponse> {
  return send<LibraryOpResponse>('/photos/restore', 'POST', body);
}

/** `POST {L}/trash/empty`: a dry run answers the counts to show; the real call needs the
 *  count the person saw and starts the job that erases. */
export function emptyTrash(body: TrashEmptyRequest): Promise<TrashEmptyResponse> {
  return send<TrashEmptyResponse>('/trash/empty', 'POST', body);
}
