/**
 * The library's browse routes of chapter 9 (`{prefix}/library/...`): the folder tree. Wire models are the
 * generated `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, qs, scoped } from '$lib/api';
import type { Folders } from '$contracts/ts/libraryWire';

/** One page of folders is at most this many. */
export const FOLDER_PAGE_LIMIT = 200;

/** `GET {L}/folders`: the folders one level below `path` ('' is the top), with their photo
 *  counts and the sentence the screen shows. */
export function getFolders(
  path: string,
  cursor: string | null,
  signal?: AbortSignal,
): Promise<Folders> {
  return apiFetch<Folders>(
    `${scoped()}/library/folders${qs({ path, cursor, limit: FOLDER_PAGE_LIMIT })}`,
    {},
    signal,
  );
}
