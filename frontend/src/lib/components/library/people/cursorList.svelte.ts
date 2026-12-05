/**
 * A list read page by page in the served order, by cursor: the people of the People screen, the
 * faces of a person, the suggestions waiting for a yes or a no. The page reader is the caller's,
 * so one store serves every list. Nothing here sorts, filters or counts: the total is the
 * server's, and so is its cap. With a `cacheKey` the rows are kept for Back like `createPager`'s.
 */
import { listCache } from '$lib/listCache';
import { sameFirstPage } from '$lib/pager.svelte';

export interface Page<T> {
  items: T[];
  next_cursor: string | null;
  total: number;
  total_capped: boolean;
  total_unknown: boolean;
}

export type ReadPage<T> = (
  cursor: string | null,
  signal: AbortSignal,
) => Promise<Page<T>>;

export class CursorList<T> {
  status = $state<'loading' | 'ready' | 'failed'>('loading');
  error = $state<unknown>(null);
  items = $state.raw<T[]>([]);
  total = $state(0);
  totalCapped = $state(false);
  totalUnknown = $state(false);
  nextCursor = $state<string | null>(null);
  /** The next page is being read. */
  moreBusy = $state(false);
  moreError = $state<unknown>(null);

  /** Where the restored list was scrolled to, until a read replaces it; null otherwise. */
  restoredScroll = $state<number | null>(null);

  readonly #read: ReadPage<T>;
  readonly #cacheKey: () => string | null;
  #ctrl = new AbortController();

  constructor(read: ReadPage<T>, cacheKey: () => string | null = () => null) {
    this.#read = read;
    this.#cacheKey = cacheKey;
  }

  /** The list's `listCache` key now; null when it keeps nothing. */
  get keptKey(): string | null {
    return this.#cacheKey();
  }

  /**
   * Opens the screen: the rows the last visit had read show at once and the first page is read in
   * the background. When it matches the kept first page the kept rows stay, else the served rows
   * replace them; a failed background read keeps what was shown.
   */
  async restore(): Promise<void> {
    const key = this.keptKey;
    const kept = key ? listCache.get<T>(key) : undefined;
    if (!key || !kept) return this.load();
    this.#ctrl.abort();
    this.#ctrl = new AbortController();
    const signal = this.#ctrl.signal;
    this.items = [...kept.rows];
    this.total = kept.total;
    this.totalCapped = kept.totalCapped;
    this.totalUnknown = kept.totalUnknown;
    this.nextCursor = kept.nextCursor;
    this.restoredScroll = kept.scrollTop;
    this.error = null;
    this.moreError = null;
    this.status = 'ready';
    try {
      const res = await this.#read(null, signal);
      if (signal.aborted || sameFirstPage(res, res.items, kept)) return;
      listCache.forget(key);
      this.#apply(res);
      this.restoredScroll = null;
    } catch {
      if (!signal.aborted) listCache.forget(key);
    }
  }

  /** Keeps the rows as they are now, with the scroll position, for the next `restore`. */
  remember(scrollTop: number): void {
    const key = this.keptKey;
    if (!key || this.status !== 'ready') return;
    listCache.put<T>(key, {
      rows: [...this.items],
      nextCursor: this.nextCursor,
      total: this.total,
      totalCapped: this.totalCapped,
      totalUnknown: this.totalUnknown,
      firstIndex: 0,
      scrollTop,
    });
  }

  #apply(res: Page<T>): void {
    this.items = res.items;
    this.total = res.total;
    this.totalCapped = res.total_capped;
    this.totalUnknown = res.total_unknown;
    this.nextCursor = res.next_cursor;
  }

  /** Reads the first page. `quiet` keeps the items on screen until the fresh page arrives
   *  (after a write), instead of showing the loading state. */
  async load(quiet = false): Promise<void> {
    this.#ctrl.abort();
    this.#ctrl = new AbortController();
    const signal = this.#ctrl.signal;
    if (!quiet) this.status = 'loading';
    this.restoredScroll = null;
    this.error = null;
    this.moreError = null;
    try {
      const res = await this.#read(null, signal);
      this.#apply(res);
      this.status = 'ready';
    } catch (e) {
      if (signal.aborted) return;
      this.error = e;
      this.status = 'failed';
    }
  }

  /** Reads the next page and appends it. */
  async more(): Promise<void> {
    if (this.moreBusy || this.nextCursor === null) return;
    const signal = this.#ctrl.signal;
    this.moreBusy = true;
    this.moreError = null;
    try {
      const res = await this.#read(this.nextCursor, signal);
      this.items = [...this.items, ...res.items];
      this.nextCursor = res.next_cursor;
    } catch (e) {
      if (signal.aborted) return;
      this.moreError = e;
    } finally {
      this.moreBusy = false;
    }
  }

  /**
   * Takes the rows `match` names off the list at once, because an act on them is on its way: the
   * next cursor stays (a keyset cursor names a place in the order, so the rest of the list is still
   * right), and the total falls by `fewer`, the count the server served. Returns the way back, which
   * puts each row where it was when the act is refused.
   */
  withdraw(match: (item: T) => boolean, fewer: number): () => void {
    const gone: [number, T][] = [];
    this.items = this.items.filter((item, i) => {
      if (!match(item)) return true;
      gone.push([i, item]);
      return false;
    });
    this.total = Math.max(0, this.total - fewer);
    return () => {
      const back = [...this.items];
      for (const [i, item] of gone) back.splice(i, 0, item);
      this.items = back;
      this.total += fewer;
    };
  }

  /** Changes the rows `match` names at once (an act that keeps them in the list is on its way);
   *  returns the way back to the rows as they were. */
  patch(match: (item: T) => boolean, change: (item: T) => T): () => void {
    // eslint-disable-next-line svelte/prefer-svelte-reactivity -- closure-held lookup for the way back, never read by a template
    const was = new Map<T, T>();
    this.items = this.items.map((item) => {
      if (!match(item)) return item;
      const next = change(item);
      was.set(next, item);
      return next;
    });
    return () => {
      this.items = this.items.map((item) => was.get(item) ?? item);
    };
  }

  dispose(): void {
    this.#ctrl.abort();
  }
}
