/**
 * The search screen's address: the words and the filter terms, in a form a person can share.
 * Object classes use the library's own `class` key (`filterOf`); the other terms are named by
 * what they are. Reading and writing are inverses.
 */
import type { LibraryFilter } from '$contracts/ts/libraryWire';
import { filterOf, libraryHref, writeBrowseTerms } from '$lib/library/libraryUrl';

export interface SearchState {
  q: string;
  filter: LibraryFilter;
}

type SearchUrl = { searchParams: Pick<URLSearchParams, 'get' | 'getAll'> };

const LISTS = [
  ['place', 'place'],
  ['camera', 'camera_model'],
  ['lens', 'lens_model'],
  ['keyword', 'keyword'],
  ['person', 'person'],
] as const;

/** The words and the filter an address carries; nothing narrowed without any. */
export function searchStateOf(url: SearchUrl): SearchState {
  const params = url.searchParams;
  const filter: LibraryFilter = {
    ...filterOf(url),
    text: params.get('text'),
    album: params.get('album'),
  };
  for (const [param, key] of LISTS) {
    const values = params.getAll(param);
    filter[key] = values.length > 0 ? values : null;
  }
  return { q: params.get('q') ?? '', filter };
}

/** The query string (without the `?`) of a state; empty for no words and no filter. */
export function searchQueryOf(state: SearchState): string {
  const params = new URLSearchParams();
  const { filter } = state;
  if (state.q) params.set('q', state.q);
  for (const name of filter.class_name ?? []) params.append('class', name);
  for (const [param, key] of LISTS) {
    for (const value of filter[key] ?? []) params.append(param, value);
  }
  if (filter.taken_from) params.set('from', filter.taken_from);
  if (filter.taken_to) params.set('to', filter.taken_to);
  if (filter.text) params.set('text', filter.text);
  if (filter.album) params.set('album', filter.album);
  if (filter.geo_bbox) params.set('bbox', filter.geo_bbox.join(','));
  writeBrowseTerms(params, filter);
  return params.toString();
}

/** The app path of a search, for `resolve()` and `goto()`. */
export function searchHref(state: SearchState, slug?: string): string {
  const query = searchQueryOf(state);
  return `${libraryHref('/library/search', slug)}${query ? `?${query}` : ''}`;
}
