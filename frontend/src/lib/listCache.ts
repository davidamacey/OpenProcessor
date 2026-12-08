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
import type { VirtualizerProps } from 'virtua/svelte';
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
  return [scoped(), route, parts.join('&')].join('|');
}

/** An LRU of a few entries, each with a weight (its rows), and the scroll position it was left at. */
export class LruCache<V extends { scrollTop: number }> {
  // A Map keeps insertion order; the first key is the least recently used.
  readonly #entries = new Map<string, V>();
  readonly #maxEntries: number;
  readonly #maxWeight: number;
  readonly #weigh: (entry: V) => number;

  constructor(maxEntries: number, maxWeight: number, weigh: (entry: V) => number) {
    this.#maxEntries = maxEntries;
    this.#maxWeight = maxWeight;
    this.#weigh = weigh;
  }

  get size(): number {
    return this.#entries.size;
  }

  get(key: string): V | undefined {
    const found = this.#entries.get(key);
    if (!found) return undefined;
    this.#entries.delete(key);
    this.#entries.set(key, found);
    return found;
  }

  put(key: string, entry: V): void {
    this.#entries.delete(key);
    if (this.#weigh(entry) > this.#maxWeight) return;
    this.#entries.set(key, entry);
    while (this.#entries.size > this.#maxEntries) {
      this.#entries.delete(this.#entries.keys().next().value!);
    }
  }

  /** Records where the entry is scrolled to; an entry that is not held has no position to keep. */
  setScroll(key: string, scrollTop: number): void {
    const found = this.#entries.get(key);
    if (found) found.scrollTop = scrollTop;
  }

  forget(key: string): void {
    this.#entries.delete(key);
  }

  clear(): void {
    this.#entries.clear();
  }
}

export class ListCache extends LruCache<ListEntry<unknown>> {
  constructor(maxLists = MAX_LISTS, maxRows = MAX_ROWS) {
    super(maxLists, maxRows, (entry) => entry.rows.length);
  }

  override get<T>(key: string): ListEntry<T> | undefined {
    return super.get(key) as ListEntry<T> | undefined;
  }

  override put<T>(key: string, entry: ListEntry<T>): void {
    super.put(key, entry);
  }
}

export const listCache = new ListCache();
onProjectChange(() => listCache.clear());

/** The measured row sizes of a virtual list, as virtua hands them out. */
export type LayoutSnapshot = NonNullable<VirtualizerProps<unknown>['cache']>;

/** What a virtual list measured: valid only for the same number of rows at the same width. */
export interface LayoutEntry {
  snapshot: LayoutSnapshot;
  rows: number;
  width: number;
  scrollTop: number;
}

/**
 * The measured row sizes of the lists in `listCache`, under the same key, so Back lays a long
 * list out at its true height before a row is drawn and the kept scroll position lands on the row
 * the person left. Bounded the same two ways; dropped with the project.
 */
export const layoutCache = new LruCache<LayoutEntry>(
  MAX_LISTS,
  MAX_ROWS,
  (entry) => entry.rows,
);
onProjectChange(() => layoutCache.clear());
