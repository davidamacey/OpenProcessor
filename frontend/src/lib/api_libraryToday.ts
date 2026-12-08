/**
 * The library's day (`{prefix}/library/...`): today's card, the mark that a person opened a
 * memory from it, and the two answers to an album suggestion. Wire models are the generated
 * `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, scoped } from '$lib/api';
import type { SmartAlbum, Today } from '$contracts/ts/libraryWire';

const id = encodeURIComponent;

/** `GET {L}/today`: the day's picks, photos, birthdays and album suggestions; writes nothing. */
export function getToday(signal?: AbortSignal): Promise<Today> {
  return apiFetch<Today>(`${scoped()}/library/today`, {}, signal);
}

/** `POST {L}/memories/{memory_id}/opened`: the person opened this memory from today's card. */
export function markMemoryOpened(memoryId: string): Promise<void> {
  return apiFetch<void>(`${scoped()}/library/memories/${id(memoryId)}/opened`, {
    method: 'POST',
  });
}

/** `POST {L}/calendar/albums/{smart_album_id}/save`: make the suggested album. */
export function saveCalendarAlbum(albumId: string): Promise<SmartAlbum> {
  return apiFetch<SmartAlbum>(`${scoped()}/library/calendar/albums/${id(albumId)}/save`, {
    method: 'POST',
  });
}

/** `POST {L}/calendar/albums/{smart_album_id}/dismiss`: "Not now"; it is not suggested again. */
export function dismissCalendarAlbum(albumId: string): Promise<SmartAlbum> {
  return apiFetch<SmartAlbum>(
    `${scoped()}/library/calendar/albums/${id(albumId)}/dismiss`,
    { method: 'POST' },
  );
}
