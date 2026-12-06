/**
 * The library's places, tracks and search routes (`{prefix}/library/...`): the place drill-down,
 * the GPS tracks and one track's line and points, the combined search with its type-ahead
 * suggestions, and the facet counts beside it. Wire models are the generated
 * `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, qs, scoped } from '$lib/api';
import type {
  AskAnswer,
  AskRequest,
  Facets,
  JobRefWire,
  LibraryFilter,
  LibrarySearch,
  Places,
  SearchSuggest,
  Track,
  Tracks,
  Understood,
} from '$contracts/ts/libraryWire';

/** One page of places, tracks or search results is at most this many entries. */
export const PLACES_PAGE_LIMIT = 200;
/** A track's points come in pages of at most this many (`TrackQuery.limit`). */
export const TRACK_POINTS_LIMIT = 2000;

/** `GET {L}/places`: the places of one level, optionally inside one parent place. */
export function getPlaces(
  query: { level: string; parent: string | null; cursor: string | null },
  signal?: AbortSignal,
): Promise<Places> {
  return apiFetch<Places>(
    `${scoped()}/library/places${qs({ ...query, limit: PLACES_PAGE_LIMIT })}`,
    {},
    signal,
  );
}

/** `GET {L}/tracks`: the GPS tracks of the library, newest first as served. */
export function getTracks(
  query: { cursor: string | null },
  signal?: AbortSignal,
): Promise<Tracks> {
  return apiFetch<Tracks>(
    `${scoped()}/library/tracks${qs({ ...query, limit: PLACES_PAGE_LIMIT })}`,
    {},
    signal,
  );
}

/** `GET {L}/tracks/{id}`: one track with its line, one page of points and the photos along it. */
export function getTrack(
  trackId: string,
  query: { points_cursor: string | null },
  signal?: AbortSignal,
): Promise<Track> {
  return apiFetch<Track>(
    `${scoped()}/library/tracks/${encodeURIComponent(trackId)}${qs({
      ...query,
      limit: TRACK_POINTS_LIMIT,
    })}`,
    {},
    signal,
  );
}
/** `GET {L}/search`: photos matching the words (and the filter), best match first. */
export function getSearch(
  query: LibraryFilter & {
    q: string | null;
    language?: string | null;
    cursor: string | null;
    limit: number;
  },
  signal?: AbortSignal,
): Promise<LibrarySearch> {
  return apiFetch<LibrarySearch>(
    `${scoped()}/library/search${qs({ ...query })}`,
    {},
    signal,
  );
}

/** `GET {L}/search/suggest`: what the words typed so far could mean (a place, a keyword, ...). */
export function getSearchSuggest(
  q: string,
  signal?: AbortSignal,
): Promise<SearchSuggest> {
  return apiFetch<SearchSuggest>(
    `${scoped()}/library/search/suggest${qs({ q })}`,
    {},
    signal,
  );
}

/** `GET {L}/facets`: counts of the values of each field, among the photos the filter keeps. */
export function getFacets(
  query: LibraryFilter & { fields: readonly string[]; limit: number },
  signal?: AbortSignal,
): Promise<Facets> {
  return apiFetch<Facets>(`${scoped()}/library/facets${qs({ ...query })}`, {}, signal);
}

/** `GET {L}/search/understand`: what a sentence means as chips, the words left over and the `query`
 *  to search. `drop` takes chips out (their typed words go back to the words); `pick` chooses another
 *  reading of a chip; `apply` turns offered chips (keywords, objects) into filters. */
export function understand(
  query: {
    q: string;
    drop: readonly string[];
    pick: readonly string[];
    apply: readonly string[];
  },
  signal?: AbortSignal,
): Promise<Understood> {
  return apiFetch<Understood>(
    `${scoped()}/library/search/understand${qs({ ...query })}`,
    {},
    signal,
  );
}

/** `POST {L}/search/ask`: starts the job that reads a question by rules (no model). */
export function ask(question: string, signal?: AbortSignal): Promise<JobRefWire> {
  const body: AskRequest = { question };
  return apiFetch<JobRefWire>(
    `${scoped()}/library/search/ask`,
    {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(body),
    },
    signal,
  );
}

/** `GET {L}/search/ask/{job_id}`: the state of a question and, when done, its chips. */
export function askAnswer(jobId: string, signal?: AbortSignal): Promise<AskAnswer> {
  return apiFetch<AskAnswer>(
    `${scoped()}/library/search/ask/${encodeURIComponent(jobId)}`,
    {},
    signal,
  );
}
