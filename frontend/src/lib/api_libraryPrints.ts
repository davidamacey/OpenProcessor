/**
 * The library's print routes (`{prefix}/library/prints`): the profiles and sizes a document can
 * be made for, starting one, and reading it. Wire models are the generated
 * `contracts/ts/libraryWire.ts`. The picture bytes are never fetched here: a page requests the
 * served `thumb_url`.
 */
import { apiFetch, qs, scoped } from '$lib/api';
import type {
  PrintCandidates,
  PrintCreate,
  PrintDocument,
  PrintEdit,
  PrintOutput,
  PrintOutputStarted,
  PrintProfiles,
  PrintStarted,
  PrintTemplates,
  Prints,
} from '$contracts/ts/libraryWire';

const JSON_HEADERS = { 'content-type': 'application/json' };

const id = encodeURIComponent;

/** One page of documents is at most this many. */
export const PRINTS_LIMIT = 50;

/** `GET {L}/prints/profiles`: the kinds, profiles, page sizes and print sizes, with the
 *  library's default profile and page size. */
export function getPrintProfiles(signal?: AbortSignal): Promise<PrintProfiles> {
  return apiFetch<PrintProfiles>(`${scoped()}/library/prints/profiles`, {}, signal);
}

/** `POST {L}/prints`: starts the layout job; 422 with the served sentence when the source is
 *  empty or too small. */
export function createPrint(body: PrintCreate): Promise<PrintStarted> {
  return apiFetch<PrintStarted>(`${scoped()}/library/prints`, {
    method: 'POST',
    headers: JSON_HEADERS,
    body: JSON.stringify(body),
  });
}

/** `GET {L}/prints/{print_id}`: the document as it stands, a slot whose photo may no longer be
 *  printed served as `stale`. */
export function getPrint(printId: string, signal?: AbortSignal): Promise<PrintDocument> {
  return apiFetch<PrintDocument>(`${scoped()}/library/prints/${id(printId)}`, {}, signal);
}

/** `GET {L}/prints`: the documents, newest first, paged by the served cursor. */
export function listPrints(cursor: string | null, signal?: AbortSignal): Promise<Prints> {
  return apiFetch<Prints>(
    `${scoped()}/library/prints${qs({ cursor, limit: PRINTS_LIMIT })}`,
    {},
    signal,
  );
}

/** `DELETE {L}/prints/{print_id}`: deletes the document, its exported files included. */
export function deletePrint(printId: string): Promise<void> {
  return apiFetch<void>(`${scoped()}/library/prints/${id(printId)}`, {
    method: 'DELETE',
  });
}

/** `PUT {L}/prints/{print_id}`: one edit against the revision on screen; 409 when it is behind,
 *  422 with the served sentence when the edit would cut a face, break a crop's shape or a text's
 *  length. Answers the document as it now stands. */
export function putPrint(printId: string, edit: PrintEdit): Promise<PrintDocument> {
  return apiFetch<PrintDocument>(`${scoped()}/library/prints/${id(printId)}`, {
    method: 'PUT',
    headers: JSON_HEADERS,
    body: JSON.stringify(edit),
  });
}

/** `GET {L}/prints/{print_id}/candidates`: the photos that could fill one slot, each with its
 *  resolution there, paged by the served cursor. */
export function getPrintCandidates(
  printId: string,
  pageId: string,
  slotId: string,
  cursor: string | null,
  signal?: AbortSignal,
): Promise<PrintCandidates> {
  return apiFetch<PrintCandidates>(
    `${scoped()}/library/prints/${id(printId)}/candidates${qs({ page_id: pageId, slot_id: slotId, cursor })}`,
    {},
    signal,
  );
}

/** `GET {L}/prints/templates?kind=`: the page templates of one kind, with their slots and text
 *  boxes as fractions of the live area. */
export function getPrintTemplates(
  kind: string,
  signal?: AbortSignal,
): Promise<PrintTemplates> {
  return apiFetch<PrintTemplates>(
    `${scoped()}/library/prints/templates${qs({ kind })}`,
    {},
    signal,
  );
}

/** `POST {L}/prints/{print_id}/export`: queues the file; 422 with the served sentence when a
 *  photo can no longer be printed or the document is too large. */
export function exportPrint(printId: string): Promise<PrintOutputStarted> {
  return apiFetch<PrintOutputStarted>(
    `${scoped()}/library/prints/${id(printId)}/export`,
    {
      method: 'POST',
    },
  );
}

/** `GET {L}/prints/{print_id}/output`: the newest export of the document, with its progress and,
 *  once written, the served `file_url`. */
export function getPrintOutput(
  printId: string,
  signal?: AbortSignal,
): Promise<PrintOutput> {
  return apiFetch<PrintOutput>(
    `${scoped()}/library/prints/${id(printId)}/output`,
    {},
    signal,
  );
}
