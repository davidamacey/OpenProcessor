<script lang="ts" module>
  /** What a list that keeps itself for Back offers (`createPager`, `CursorList`). */
  export interface KeptList {
    /** The list's `listCache` key; null when it keeps nothing. */
    readonly keptKey: string | null;
    /** Where the restored list was scrolled to; null when it is not a restore. */
    readonly restoredScroll: number | null;
    /** Keeps the rows as they are now, with the scroll position. */
    remember(scrollTop: number): void;
  }
</script>

<script lang="ts" generics="T">
  /**
   * A long list drawn as a window: only the rows near the screen are in the page, however many the
   * list holds. It wraps virtua's `Virtualizer` (https://github.com/inokawa/virtua) once, on the
   * screen's own scroll container, so the page header, the filters and the list's foot
   * (`InfiniteFooter`) scroll with it and nothing about the page's layout changes.
   *
   * - `pack` makes the rows from the items and the measured width: `listPack` (a row per item),
   *   `gridPack` (tiles in as many columns as fit) or a layout of the caller's (justified photos).
   *   Row heights are measured, never guessed.
   * - The feed pattern (https://www.w3.org/WAI/ARIA/apg/patterns/feed/): `role="feed"`,
   *   `aria-busy` while a page is on its way, each item an `article` with `aria-posinset` and
   *   `aria-setsize` (-1 while the total is not known), Page Down and Page Up between items
   *   (`$lib/virtual/feedKeys`). The row that holds the focus stays mounted when it is scrolled
   *   out of view, so the focus is never lost.
   * - Back: with `kept`, the measured sizes are kept in `layoutCache` beside the list's rows, and
   *   the scroll position the list restored is applied once the rows are laid out.
   */
  import { onDestroy, untrack, type Snippet } from 'svelte';
  import { Virtualizer, type VirtualizerHandle } from 'virtua/svelte';
  import { restoreScroll } from '$lib/actions/restoreScroll';
  import { findScrollRoot } from '$lib/actions/scrollRoot';
  import { layoutCache, type LayoutSnapshot } from '$lib/listCache';
  import type { Box } from '$lib/library/timelineLayout';
  import { registerFeed } from '$lib/virtual/feedKeys';
  import { listPack, rowOfItem, type Pack } from '$lib/virtual/pack';

  interface Props {
    items: readonly T[];
    /** Stable identity of an item. */
    itemKey: (item: T) => string;
    /** One item. `box` is its place inside its row when the pack lays the row out itself. */
    item: Snippet<[item: T, index: number, box: Box | undefined]>;
    /** The feed's accessible name ("People"). */
    label: string;
    /** Rows from items and width; one row per item when absent. */
    pack?: Pack<T>;
    /** The served total, with its two flags; sets `aria-setsize`. */
    total?: number;
    capped?: boolean;
    unknown?: boolean;
    /** A page is on its way. */
    busy?: boolean;
    /** Space between tiles of a row, and under each row, in pixels. */
    columnGap?: number;
    rowGap?: number;
    /** The list as `createPager` or `CursorList` keeps it for Back. */
    kept?: KeptList;
    testid?: string;
  }
  let {
    items,
    itemKey,
    item,
    label,
    pack = listPack,
    total = 0,
    capped = false,
    unknown = true,
    busy = false,
    columnGap = 0,
    rowGap = 0,
    kept,
    testid,
  }: Props = $props();

  let host = $state<HTMLElement>();
  let width = $state(0);
  let scroller = $state<HTMLElement>();
  let startMargin = $state(0);
  let virt = $state<VirtualizerHandle>();
  let focusedRow = $state<number | null>(null);

  const ready = $derived(scroller !== undefined && width > 0);
  const rows = $derived(ready ? pack(items, width) : []);
  const setSize = $derived(unknown || capped ? -1 : Math.max(total, items.length));
  const keepMounted = $derived(focusedRow === null ? undefined : [focusedRow]);

  // What Back needs, taken as the person scrolls and once more as the list goes.
  let lastTop = 0;
  let lastLayout: LayoutSnapshot | undefined;
  // Read once, when the virtualiser is made: it takes its sizes at construction only. Only
  // `ready` is tracked, so the sizes are looked up when the list first has a width.
  const savedLayout = $derived.by(() => {
    if (!ready) return undefined;
    return untrack(() => {
      const saved = kept?.keptKey ? layoutCache.get(kept.keptKey) : undefined;
      return saved && saved.rows === rows.length && saved.width === width
        ? saved.snapshot
        : undefined;
    });
  });

  function capture(): void {
    lastLayout = virt?.getCache() ?? lastLayout;
  }

  onDestroy(() => {
    capture();
    const key = kept?.keptKey;
    if (!key || rows.length === 0) return;
    if (lastLayout) {
      layoutCache.put(key, {
        snapshot: lastLayout,
        rows: rows.length,
        width,
        scrollTop: 0,
      });
    }
    // The position is the last one scrolled to: leaving the screen shrinks the pane, which clamps
    // `scrollTop` before this runs.
    kept?.remember(lastTop);
  });

  $effect(() => {
    const el = scroller;
    if (!el) return;
    const note = (): void => {
      lastTop = el.scrollTop;
    };
    el.addEventListener('scroll', note, { passive: true });
    return () => el.removeEventListener('scroll', note);
  });

  // The scroller is the screen's own: the nearest ancestor that scrolls.
  $effect(() => {
    if (!host) return;
    scroller = findScrollRoot(host) ?? host.parentElement ?? undefined;
  });

  // The list starts below whatever the screen puts above it, which grows and shrinks: measure the
  // distance again when the scroller or anything between it and the list changes size.
  $effect(() => {
    const top = host;
    const root = scroller;
    if (!top || !root) return;
    const measure = (): void => {
      startMargin = Math.max(
        0,
        Math.round(
          top.getBoundingClientRect().top -
            root.getBoundingClientRect().top -
            root.clientTop +
            root.scrollTop,
        ),
      );
    };
    measure();
    const watch = new ResizeObserver(measure);
    for (
      let el: HTMLElement | null = top;
      el;
      el = el === root ? null : el.parentElement
    ) {
      watch.observe(el);
    }
    return () => watch.disconnect();
  });

  // The position Back restores, applied once the rows (and so the scroller's height) are in.
  $effect(() => {
    const top = kept?.restoredScroll ?? null;
    if (!scroller || top === null || !virt) return;
    const action = restoreScroll(scroller, { top, ready: true });
    return () => action?.destroy?.();
  });

  const itemOf = (el: Element | null): number | null => {
    const index = el?.closest<HTMLElement>('[data-feed-index]')?.dataset.feedIndex;
    return index === undefined ? null : Number(index);
  };

  $effect(() => {
    if (!host) return;
    const feed = host;
    const enter = (e: FocusEvent): void => {
      const index = itemOf(e.target as Element);
      focusedRow = index === null ? null : rowOfItem(rows, index);
    };
    const leave = (e: FocusEvent): void => {
      if (!feed.contains(e.relatedTarget as Node | null)) focusedRow = null;
    };
    feed.addEventListener('focusin', enter);
    feed.addEventListener('focusout', leave);
    return () => {
      feed.removeEventListener('focusin', enter);
      feed.removeEventListener('focusout', leave);
    };
  });

  // An item is its own stacking context (virtua sets `contain: layout`), so a menu opened inside
  // a row would sit under the next row; the row that holds the focus or an open control rises.
  const ITEM_CLASS = 'focus-within:z-10 has-[[aria-expanded=true]]:z-10';
  const FOCUSABLE =
    'a[href], button:not([disabled]), input:not([disabled]), [tabindex="0"]';
  const nextFrame = (): Promise<void> =>
    new Promise((done) => requestAnimationFrame(() => done()));

  /** Scrolls item `index` into view and, once its row is mounted, puts the focus on it. */
  async function focusItem(index: number): Promise<void> {
    scrollToItem(index);
    for (let frame = 0; frame < 20; frame++) {
      const article = host?.querySelector<HTMLElement>(`[data-feed-index="${index}"]`);
      if (article) {
        const target = article.querySelector<HTMLElement>(FOCUSABLE) ?? article;
        if (target === article) article.tabIndex = -1;
        target.focus();
        return;
      }
      await nextFrame();
    }
  }

  $effect(() => {
    if (!host) return;
    const feed = host;
    return registerFeed({
      contains: (el) => !!el && feed.contains(el),
      step(delta) {
        const at = itemOf(document.activeElement);
        if (at === null) return;
        const next = Math.min(items.length - 1, Math.max(0, at + delta));
        if (next !== at) void focusItem(next);
      },
    });
  });

  /** Scrolls so that item `index` is on screen (it may not be mounted until it is). */
  export function scrollToItem(
    index: number,
    align: 'start' | 'center' | 'nearest' = 'nearest',
  ): void {
    const row = rowOfItem(rows, index);
    if (row >= 0) virt?.scrollToIndex(row, { align });
  }

  const rowStyle = (row: (typeof rows)[number]): string => {
    if (row.height !== undefined) return `position:relative;height:${row.height}px`;
    if (row.columns !== undefined) {
      return `display:grid;grid-template-columns:repeat(${row.columns},minmax(0,1fr));column-gap:${columnGap}px`;
    }
    return '';
  };
</script>

<div
  bind:this={host}
  bind:clientWidth={width}
  role="feed"
  aria-label={label}
  aria-busy={busy}
  data-testid={testid}
>
  {#if ready}
    <Virtualizer
      bind:this={virt}
      data={rows}
      getKey={(row) => itemKey(items[row.start]!)}
      scrollRef={scroller}
      {startMargin}
      {keepMounted}
      cache={savedLayout}
      itemProps={() => ({ class: ITEM_CLASS })}
      onscrollend={capture}
    >
      {#snippet children(row)}
        <div style:padding-bottom="{rowGap}px">
          <div style={rowStyle(row)}>
            {#each { length: row.end - row.start } as _, offset (itemKey(items[row.start + offset]!))}
              {@const index = row.start + offset}
              <div
                role="article"
                class="contents"
                aria-posinset={index + 1}
                aria-setsize={setSize}
                data-feed-index={index}
              >
                {@render item(items[index]!, index, row.boxes?.[offset])}
              </div>
            {/each}
          </div>
        </div>
      {/snippet}
    </Virtualizer>
  {/if}
</div>
