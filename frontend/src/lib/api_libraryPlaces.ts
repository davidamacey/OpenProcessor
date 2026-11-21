/**
 * The library's search routes (`{prefix}/library/...`): the combined search, its type-ahead
 * suggestions and the facet counts beside it. Wire models are the generated
 * `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, qs, scoped } from '$lib/api';
import type {
  Facets,
  LibraryFilter,
  LibrarySearch,
  SearchSuggest,
} from '$contracts/ts/libraryWire';

/** `GET {L}/search`: photos matching the words (and the filter), best match first. */
export function getSearch(
  query: LibraryFilter & { q: string | null; cursor: string | null; limit: number },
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
