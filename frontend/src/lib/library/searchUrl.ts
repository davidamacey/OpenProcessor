/**
 * The search screen's address: the words and the filter terms, in a form a person can share.
 * Object classes use the library's own `class` key (`filterOf`); the other terms are named by
 * what they are. `saved_search` is a saved search the address opens (its words or example photo
 * and terms are read from the library). Reading and writing are inverses.
 */
import type { LibraryFilter } from '$contracts/ts/libraryWire';
import { filterOf, libraryHref, writeBrowseTerms } from '$lib/library/libraryUrl';

export interface SearchState {
  q: string;
  filter: LibraryFilter;
  /** Chips of the understood sentence the person took out (`drop`). */
  drop?: readonly string[];
  /** Chips whose other reading the person chose (`pick`). */
  pick?: readonly string[];
  /** Offered chips (a keyword, an object) the person turned into filters (`apply`). */
  apply?: readonly string[];
  /** The box holds a question for the model, not a sentence for the rules. */
  ask?: boolean;
}

/** What `searchStateOf` reads: the sentence parts are always there. */
export type ReadSearchState = SearchState &
  Required<Pick<SearchState, 'drop' | 'pick' | 'apply' | 'ask'>>;

type SearchUrl = { searchParams: Pick<URLSearchParams, 'get' | 'getAll'> };

const LISTS = [
  ['place', 'place'],
  ['camera', 'camera_model'],
  ['lens', 'lens_model'],
  ['keyword', 'keyword'],
  ['person', 'person'],
] as const;

/** The words and the filter an address carries; nothing narrowed without any. */
export function searchStateOf(url: SearchUrl): ReadSearchState {
  const params = url.searchParams;
  const filter: LibraryFilter = {
    ...filterOf(url),
    text: params.get('text'),
    album: params.get('album'),
    smart_album: params.get('saved_search'),
  };
  for (const [param, key] of LISTS) {
    const values = params.getAll(param);
    filter[key] = values.length > 0 ? values : null;
  }
  return {
    q: params.get('q') ?? '',
    filter,
    drop: params.getAll('drop'),
    pick: params.getAll('pick'),
    apply: params.getAll('apply'),
    ask: params.get('ask') === '1',
  };
}

function writeSentenceParts(params: URLSearchParams, state: SearchState): void {
  for (const id of state.drop ?? []) params.append('drop', id);
  for (const id of state.pick ?? []) params.append('pick', id);
  for (const id of state.apply ?? []) params.append('apply', id);
  if (state.ask) params.set('ask', '1');
}

/** The query string (without the `?`) of a state; empty for no words and no filter. */
export function searchQueryOf(state: SearchState): string {
  const params = new URLSearchParams();
  const { filter } = state;
  if (state.q) params.set('q', state.q);
  writeSentenceParts(params, state);
  for (const name of filter.class_name ?? []) params.append('class', name);
  for (const [param, key] of LISTS) {
    for (const value of filter[key] ?? []) params.append(param, value);
  }
  if (filter.taken_from) params.set('from', filter.taken_from);
  if (filter.taken_to) params.set('to', filter.taken_to);
  if (filter.text) params.set('text', filter.text);
  if (filter.album) params.set('album', filter.album);
  if (filter.smart_album) params.set('saved_search', filter.smart_album);
  if (filter.geo_bbox) params.set('bbox', filter.geo_bbox.join(','));
  writeBrowseTerms(params, filter);
  return params.toString();
}

const SERVED_LISTS = [
  ...LISTS.map(([, key]) => key),
  'class_name',
  'person_any',
] as const;

/**
 * The filter of a search with the filter of an understood sentence added: the served lists join
 * the lists the person chose (no value twice), a served date or text or album replaces the old
 * one, and a grouped filter the person built is kept (the served one fills an empty place). The
 * served filter may leave a term out, which reads as none.
 */
export function mergeUnderstood(
  base: LibraryFilter,
  served: Partial<LibraryFilter>,
): LibraryFilter {
  const out: LibraryFilter = { ...base };
  for (const key of SERVED_LISTS) {
    const fresh = served[key] ?? [];
    if (fresh.length === 0) continue;
    const kept = base[key] ?? [];
    out[key] = [...kept, ...fresh.filter((v) => !kept.includes(v))];
  }
  for (const key of ['taken_from', 'taken_to', 'text', 'album'] as const) {
    out[key] = served[key] ?? base[key] ?? null;
  }
  out.rule = base.rule ?? served.rule ?? null;
  return out;
}

/** The app path of a search, for `resolve()` and `goto()`. */
export function searchHref(state: SearchState, slug?: string): string {
  const query = searchQueryOf(state);
  return `${libraryHref('/library/search', slug)}${query ? `?${query}` : ''}`;
}
