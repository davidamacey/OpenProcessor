/**
 * The library's browse routes of chapter 9 (`{prefix}/library/...`): the folder tree, the rule presets, "Save this search" and the colours a photo can be searched by. Wire models are the
 * generated `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, qs, scoped } from '$lib/api';
import type {
  ColourChoices,
  Folders,
  RulePresets,
  SearchSaveRequest,
  SmartAlbum,
} from '$contracts/ts/libraryWire';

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

/** `GET {L}/rules/presets`: ready-made rules the person can start a smart album from. */
export function getRulePresets(signal?: AbortSignal): Promise<RulePresets> {
  return apiFetch<RulePresets>(`${scoped()}/library/rules/presets`, {}, signal);
}

/** `POST {L}/search/save`: the search on screen kept as a saved search. */
export function saveSearch(body: SearchSaveRequest): Promise<SmartAlbum> {
  return apiFetch<SmartAlbum>(`${scoped()}/library/search/save`, {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

/** `GET {L}/colours`: the colours photos can be searched by, with how many have none yet. */
export function getColours(signal?: AbortSignal): Promise<ColourChoices> {
  return apiFetch<ColourChoices>(`${scoped()}/library/colours`, {}, signal);
}
