/**
 * The loaded pages of a few lists, kept in memory so Back, Forward and re-opening a screen show
 * the rows and the scroll position at once while the first page is read again in the background
 * (`createPager`'s `cacheKey`; `keepScroll` for the position). It is a convenience, never the
 * truth: the server's answer replaces it, a project change empties it, and it is not written to
 * `localStorage` (the rule is that only what an API call can rebuild may live there, and only
 * `sessionStorage` holds view state; this holds neither, it dies with the tab's page).
 *
 * Bounded twice: the lists last used (an LRU, `MAX_LISTS`) and the rows of one list
 * (`MAX_ROWS`; a longer list is not kept, so a very long scroll never pins memory). A list the
 * bound refuses is dropped, never cut, because rows cut short would not match their cursor.
 */
import { scoped } from '$lib/api';
import { onProjectChange } from '$lib/projectChange';

const MAX_LISTS = 8;
const MAX_ROWS = 3000;

export interface ListEntry<T> {
  rows: readonly T[];
  nextCursor: string | null;
  total: number;
  totalCapped: boolean;
  totalUnknown: boolean;
  firstIndex: number;
  scrollTop: number;
}

/** The cache key of a list: the project (its served prefix), the list's route and its query,
 *  the query sorted by name so two spellings of one request share an entry. */
export function listKey(
  route: string,
  query: Record<string, string | number | boolean | null | undefined> = {},
): string {
  const parts = Object.entries(query)
    .filter(([, v]) => v !== null && v !== undefined)
    .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
    .map(([k, v]) => `${k}=${String(v)}`);
  return `${scoped()}|${route}|${parts.join('&')}`;
}

export class ListCache {
  // A Map keeps insertion order; the first key is the least recently used.
  readonly #lists = new Map<string, ListEntry<unknown>>();
  readonly #maxLists: number;
  readonly #maxRows: number;

  constructor(maxLists = MAX_LISTS, maxRows = MAX_ROWS) {
    this.#maxLists = maxLists;
    this.#maxRows = maxRows;
  }

  get size(): number {
    return this.#lists.size;
  }

  get<T>(key: string): ListEntry<T> | undefined {
    const found = this.#lists.get(key);
    if (!found) return undefined;
    this.#lists.delete(key);
    this.#lists.set(key, found);
    return found as ListEntry<T>;
  }

  put<T>(key: string, entry: ListEntry<T>): void {
    this.#lists.delete(key);
    if (entry.rows.length > this.#maxRows) return;
    this.#lists.set(key, entry);
    while (this.#lists.size > this.#maxLists) {
      this.#lists.delete(this.#lists.keys().next().value!);
    }
  }

  /** Records where the list is scrolled to; a list that is not held has no position to keep. */
  setScroll(key: string, scrollTop: number): void {
    const found = this.#lists.get(key);
    if (found) found.scrollTop = scrollTop;
  }

  forget(key: string): void {
    this.#lists.delete(key);
  }

  clear(): void {
    this.#lists.clear();
  }
}

export const listCache = new ListCache();
onProjectChange(() => listCache.clear());
