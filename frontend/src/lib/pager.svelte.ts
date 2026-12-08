import { apiErrorText } from '$lib/api_errors';
import { formatTotal } from '$lib/format/count';
import { listCache } from '$lib/listCache';
/**
 * Accumulating cursor loader shared by the infinite-scroll grids.
 *
 * Every grid on this app repeats the same shape: fetch the first page into a
 * fresh buffer, then append later pages by the served `next_cursor`, deduping
 * by id because the server collection shifts underneath us as crops get
 * relabeled. Hand-rolling that per page is how `loadMore` on /clusters ended
 * up dropping the `max_rank` / `min_blur_ratio` filters that `loadFirst` sent;
 * one `fetchPage(cursor)` closure per pager makes that class of drift
 * structurally impossible. No view ever sees a page number: the buffer's
 * place in the whole list is the served index of its first item.
 *
 * `items` and `total` stay writable: the pages mutate them optimistically
 * (label, discard, move) between fetches.
 */

export interface PageResult<T> {
  items: T[];
  total?: number | null;
  /** `total` stopped at the server's cap. */
  total_capped?: boolean;
  /** The count did not finish in time. */
  total_unknown?: boolean;
  /** The cursor of the next page; null or absent on the last page. */
  next_cursor?: string | null;
}

export interface Pager<T> {
  items: T[];
  total: number;
  /** `total` is the server's cap, not the whole list. */
  readonly totalCapped: boolean;
  /** The server could not count in time. */
  readonly totalUnknown: boolean;
  /** The total as the person reads it: "1,204", "10,000+" or "many". */
  readonly totalText: string;
  error: string | null;
  readonly loading: boolean;
  readonly loadingMore: boolean;
  /** True once a page has been applied to the buffer since the last reset. */
  readonly loaded: boolean;
  /** The served index of `items[0]` in the whole list: 0 after `loadFirst()`,
   *  the located index after `loadAt()`. */
  readonly firstIndex: number;
  readonly hasMore: boolean;
  /**
   * Reset and fetch the first page. With `restore` (opening the screen, not refreshing after a
   * write) and a `cacheKey`, the rows the last visit had read show at once and the first page is
   * read in the background: when it matches the cached first page the cached rows stay, else the
   * served rows replace them. A failed background read keeps the cached rows.
   */
  loadFirst(opts?: { restore?: boolean }): Promise<void>;
  /** Keeps the rows as they are now, with the scroll position, for the next `restore` of this
   *  list; call it when the screen is left. No `cacheKey`: nothing is kept. */
  remember(scrollTop: number): void;
  /** Where the restored list was scrolled to, until a read replaces it; null otherwise. */
  readonly restoredScroll: number | null;
  /** The list's `listCache` key now; null when it keeps nothing. */
  readonly keptKey: string | null;
  /** Append the next page; no-op while a fetch is in flight or at the end. */
  loadMore(): Promise<void>;
  /**
   * Starts reading the page after the buffer without adding it, so the `loadMore` that follows is
   * answered from it and the rows appear at once. One page at most is held; a reset, a page
   * that failed to read or a cursor that moved on drops it, and `loadMore` then reads as before.
   * Called while the browser is idle.
   */
  prefetch(): void;
  /**
   * Reset the buffer and fetch the page that starts at `cursor`, skipping
   * everything before it. For a deep link that resolves to an item deep in a
   * large list (rank 3000), `loadMore()` in a loop would mean one request
   * per intervening page; this issues one. `index` is the served index of the
   * first item of that page (the located item's `index`), so "N of total"
   * stays true.
   */
  loadAt(cursor: string | null, index?: number): Promise<void>;
  /** Refetch the page the buffer started at, in place of what it holds. */
  reload(): Promise<void>;
}

export interface PagerOptions<T> {
  /** Fetch one page; `null` asks for the first. Throwing surfaces on `error`. */
  fetchPage: (cursor: string | null) => Promise<PageResult<T> | null | undefined>;
  /** Stable identity for dedup across pages. */
  keyOf: (item: T) => string;
  /** Runs at the start of loadFirst, before the request. */
  onReset?: () => void;
  /** Runs when loadFirst fails, after `error` is set. */
  onLoadFirstError?: () => void;
  /** Drop fetched items before appending (e.g. already-handled ids). */
  accept?: (item: T) => boolean;
  /** The key of this list in `listCache` (`listKey(route, query)`); null or absent keeps nothing. */
  cacheKey?: () => string | null;
}

interface TotalFlags {
  capped: boolean;
  unknown: boolean;
}
const EXACT: TotalFlags = { capped: false, unknown: false };

/** What a page says about its total; a page that says nothing keeps `previous`. */
function servedFlags(
  res: { total_capped?: boolean; total_unknown?: boolean } | null | undefined,
  previous: TotalFlags,
): TotalFlags {
  return {
    capped: res?.total_capped ?? previous.capped,
    unknown: res?.total_unknown ?? previous.unknown,
  };
}

export function createPager<T>(opts: PagerOptions<T>): Pager<T> {
  let items = $state<T[]>([]);
  let total = $state<number>(0);
  let count = $state<TotalFlags>(EXACT);
  let loaded = $state<boolean>(false);
  let firstIndex = $state<number>(0);
  let loading = $state<boolean>(false);
  let loadingMore = $state<boolean>(false);
  let error = $state<string | null>(null);
  let nextCursor = $state<string | null>(null);
  let restoredScroll = $state<number | null>(null);
  // Where the buffer started, so `reload()` can refetch it in place.
  let startCursor: string | null = null;
  const hasMore = $derived(nextCursor !== null);

  // Keys of `items`, kept across pages so appending costs the page, not the buffer. It describes
  // the buffer only while `items.length === seenLength`: the pages remove and replace rows
  // optimistically, and any length the pager did not produce rebuilds the set on the next append.
  // eslint-disable-next-line svelte/prefer-svelte-reactivity -- plain bookkeeping set, never read by a template
  let seen = new Set<string>();
  let seenLength = 0;
  function seenKeys(): Set<string> {
    if (items.length !== seenLength) {
      // eslint-disable-next-line svelte/prefer-svelte-reactivity -- same: not reactive state
      seen = new Set(items.map(opts.keyOf));
      seenLength = items.length;
    }
    return seen;
  }

  // Bumped by every reset (loadFirst / loadAt / reload). loadMore() and the
  // resets each capture the epoch in effect when their fetch started; if a
  // newer reset has since started by the time a fetch resolves, its result is
  // discarded instead of applied. Without this, a loadMore() left in flight
  // when the caller triggers a fresh load (a scrolled bucket, then "Refine")
  // can resolve *after* the reload and silently append its stale page onto
  // the freshly loaded buffer.
  let epoch = 0;

  // The page after the buffer, read ahead while idle. `cursor` and `epoch` say which buffer it
  // belongs to: a page read for another one is never applied.
  let ahead: {
    cursor: string;
    epoch: number;
    page: Promise<PageResult<T> | null | undefined>;
  } | null = null;

  /** The page after the buffer: the one read ahead for this buffer (a failed read ahead is read
   *  again, so the failure shown is this read's), else read now. */
  function pageAfter(
    cursor: string,
    forEpoch: number,
  ): Promise<PageResult<T> | null | undefined> {
    const staged =
      ahead?.cursor === cursor && ahead.epoch === forEpoch ? ahead.page : null;
    ahead = null;
    return staged ? staged.catch(() => opts.fetchPage(cursor)) : opts.fetchPage(cursor);
  }

  /** Makes a served first page (or the page at `cursor`) the whole buffer. */
  function applyFirstPage(
    res: PageResult<T> | null | undefined,
    fresh: T[],
    cursor: string | null,
    index: number,
  ): void {
    items = fresh;
    // eslint-disable-next-line svelte/prefer-svelte-reactivity -- same: not reactive state
    seen = new Set(fresh.map(opts.keyOf));
    seenLength = fresh.length;
    total = res?.total ?? fresh.length;
    count = servedFlags(res, EXACT);
    nextCursor = res?.next_cursor ?? null;
    startCursor = cursor;
    firstIndex = index;
    loaded = true;
  }

  async function reset(cursor: string | null, index: number): Promise<void> {
    const myEpoch = ++epoch;
    loading = true;
    error = null;
    restoredScroll = null;
    items = [];
    total = 0;
    count = EXACT;
    loaded = false;
    nextCursor = null;
    opts.onReset?.();
    try {
      const res = await opts.fetchPage(cursor);
      // A newer reset already started (and owns `loading`): leave its result
      // alone rather than overwrite it with our now-stale fetch.
      if (myEpoch !== epoch) return;
      applyFirstPage(res, uniqueByKey(res?.items ?? [], opts), cursor, index);
    } catch (e) {
      if (myEpoch !== epoch) return;
      error = apiErrorText(e);
      opts.onLoadFirstError?.();
    } finally {
      if (myEpoch === epoch) loading = false;
    }
  }

  /** Shows the kept rows of this list, if there are any, and reads the first page behind them. */
  async function restore(): Promise<void> {
    const key = opts.cacheKey?.();
    const kept = key ? listCache.get<T>(key) : undefined;
    if (!key || !kept) return reset(null, 0);
    const myEpoch = ++epoch;
    items = [...kept.rows];
    seenLength = -1;
    total = kept.total;
    count = { capped: kept.totalCapped, unknown: kept.totalUnknown };
    nextCursor = kept.nextCursor;
    startCursor = null;
    firstIndex = kept.firstIndex;
    restoredScroll = kept.scrollTop;
    error = null;
    loaded = true;
    try {
      const res = await opts.fetchPage(null);
      if (myEpoch !== epoch) return;
      const fresh = uniqueByKey(res?.items ?? [], opts);
      if (sameFirstPage(res, fresh, kept)) return;
      listCache.forget(key);
      applyFirstPage(res, fresh, null, 0);
      restoredScroll = null;
    } catch {
      // What the person saw a moment ago stays; the next visit reads it again.
      if (myEpoch === epoch) listCache.forget(key);
    }
  }

  return {
    get items() {
      return items;
    },
    set items(next: T[]) {
      items = next;
      // The caller's array replaces ours; its keys are unknown until the next append.
      seenLength = -1;
    },
    get total() {
      return total;
    },
    set total(next: number) {
      total = next;
    },
    get totalCapped() {
      return count.capped;
    },
    get totalUnknown() {
      return count.unknown;
    },
    get totalText() {
      return formatTotal(total, count.capped, count.unknown);
    },
    get error() {
      return error;
    },
    set error(next: string | null) {
      error = next;
    },
    get loading() {
      return loading;
    },
    get loadingMore() {
      return loadingMore;
    },
    get loaded() {
      return loaded;
    },
    get firstIndex() {
      return firstIndex;
    },
    get hasMore() {
      return hasMore;
    },

    get restoredScroll() {
      return restoredScroll;
    },
    get keptKey() {
      return opts.cacheKey?.() ?? null;
    },
    loadFirst: (loadOpts) => (loadOpts?.restore ? restore() : reset(null, 0)),
    remember(scrollTop: number): void {
      const key = opts.cacheKey?.();
      if (!key || !loaded) return;
      listCache.put<T>(key, {
        rows: [...items],
        nextCursor,
        total,
        totalCapped: count.capped,
        totalUnknown: count.unknown,
        firstIndex,
        scrollTop,
      });
    },
    loadAt: (cursor, index = 0) => reset(cursor, index),
    reload: () => reset(startCursor, firstIndex),

    prefetch(): void {
      const cursor = nextCursor;
      if (cursor === null || loading || loadingMore) return;
      if (ahead?.cursor === cursor && ahead.epoch === epoch) return;
      const page = opts.fetchPage(cursor);
      // A failed read ahead is not shown: `loadMore` reads the page again and shows that failure.
      page.catch(() => {});
      ahead = { cursor, epoch, page };
    },

    async loadMore(): Promise<void> {
      if (loading || loadingMore || nextCursor === null) return;
      const myEpoch = epoch;
      const cursor = nextCursor;
      loadingMore = true;
      error = null;
      try {
        const res = await pageAfter(cursor, myEpoch);
        // A reset replaced the buffer while this page was in flight; applying
        // it now would splice a stale page onto the fresh load, so drop it.
        if (myEpoch !== epoch) return;
        // Dedup: the server collection shrinks as crops are relabeled, so a
        // later page can repeat an item an earlier page already returned.
        const fresh = unseen(res?.items ?? [], seenKeys(), opts);
        // Appended in place: a `$state` array is a proxy that reports a push as one change, where
        // re-spreading the buffer copied every loaded row on every page
        // (https://svelte.dev/docs/svelte/$state#Deep-state).
        items.push(...fresh);
        seenLength = items.length;
        total = res?.total ?? total;
        count = servedFlags(res, count);
        nextCursor = res?.next_cursor ?? null;
      } catch (e) {
        if (myEpoch === epoch) error = apiErrorText(e);
      } finally {
        // Always clear the busy flag, even if superseded — otherwise a
        // discarded stale loadMore() would leave loadingMore stuck `true`
        // and permanently block future loadMore() calls.
        loadingMore = false;
      }
    },
  };
}

/** The served first page says what the kept rows already start with, so the kept rows stay. */
export function sameFirstPage<T>(
  res: { total?: number | null } | null | undefined,
  fresh: T[],
  kept: { rows: readonly T[]; total: number },
): boolean {
  return (
    (res?.total ?? fresh.length) === kept.total &&
    JSON.stringify(fresh) === JSON.stringify(kept.rows.slice(0, fresh.length))
  );
}

/** One served page, filtered by `accept` and reduced to the first item per key. */
function uniqueByKey<T>(
  items: T[],
  opts: { keyOf: (i: T) => string; accept?: (i: T) => boolean },
): T[] {
  // eslint-disable-next-line svelte/prefer-svelte-reactivity -- local, consumed within this call
  const keys = new Set<string>();
  return items.filter((i) => {
    if (!(opts.accept?.(i) ?? true)) return false;
    const k = opts.keyOf(i);
    if (keys.has(k)) return false;
    keys.add(k);
    return true;
  });
}

/** The accepted items of a served page whose key is not in `known`, adding their keys to it. */
function unseen<T>(
  items: T[],
  known: Set<string>,
  opts: { keyOf: (i: T) => string; accept?: (i: T) => boolean },
): T[] {
  const fresh: T[] = [];
  for (const item of items) {
    const key = opts.keyOf(item);
    if (known.has(key) || !(opts.accept?.(item) ?? true)) continue;
    known.add(key);
    fresh.push(item);
  }
  return fresh;
}
