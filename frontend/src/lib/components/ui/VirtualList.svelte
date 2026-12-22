<script lang="ts" module>
  /** What a list that keeps itself for Back offers (`createPager`, `CursorList`). */
  export interface KeptList {
    /** The list's `listCache` key; null when it keeps nothing. */
    readonly keptKey: string | null;
    /** Where the restored list was scrolled to; null when it is not a restore. */
    readonly restoredScroll: number | null;
    /** Keeps the rows as they are now, with the scroll position. */
    remember(scrollTop: number): void;
    /** Starts reading the page after the loaded ones without showing it, so the next
     *  `loadMore` is answered at once. Absent on a list that is not paged. */
    prefetch?(): void;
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
   * - A new `pack` (the person moved the tile-size slider, or the width crossed a breakpoint)
   *   repacks the rows without remounting the list, and the item at the top of the screen stays
   *   at the top: the rows around it change height, so the scroll goes to its new row.
   * - Idle time after a scroll: `warm` names the picture of an item, and the next screen of items
   *   below the visible rows is loaded into the browser's cache (`PictureWarmer`, bounded and
   *   dropped as soon as the list scrolls again); near the end of what is loaded, `kept.prefetch`
   *   starts the next page.
   */
  import { onDestroy, tick, untrack, type Snippet } from 'svelte';
  import { Virtualizer, type VirtualizerHandle } from 'virtua/svelte';
  import { restoreScroll } from '$lib/actions/restoreScroll';
  import { findScrollRoot } from '$lib/actions/scrollRoot';
  import { layoutCache, type LayoutSnapshot } from '$lib/listCache';
  import type { Box } from '$lib/library/timelineLayout';
  import { registerFeed } from '$lib/virtual/feedKeys';
  import { listPack, rowOfItem, type Pack } from '$lib/virtual/pack';
  import {
    PictureWarmer,
    picturesAhead,
    whenIdle,
    type WarmPicture,
  } from '$lib/virtual/warm';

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
    /** The picture an item will show, so the next screen's can be loaded while idle; null for
     *  an item with none. */
    warm?: (item: T, box: { width: number } | undefined) => WarmPicture | null;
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
    warm,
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

  const warmer = new PictureWarmer();
  let stopIdle: (() => void) | null = null;

  /** The row at `offset` pixels of scroll (the top of the screen); the list starts `startMargin`
   *  pixels down the scroller. */
  const rowAt = (offset: number): number =>
    virt?.findItemIndex(Math.max(0, offset - startMargin)) ?? 0;

  /** What follows the screen: the next pictures are warmed and, near the end, the next page. */
  function settle(): void {
    stopIdle?.();
    stopIdle = whenIdle(() => {
      if (!virt || rows.length === 0) return;
      const top = scroller?.scrollTop ?? virt.getScrollOffset();
      const first = rowAt(top);
      const last = rowAt(top + virt.getViewportSize());
      if (warm) {
        warmer.warm(picturesAhead(rows, items, first, last, warm));
      }
      if (last >= rows.length * 0.6) kept?.prefetch?.();
    });
  }

  // The first screen of a list, and a list that has grown, is looked at once it is laid out.
  $effect(() => {
    if (virt && rows.length > 0) settle();
  });

  onDestroy(() => {
    stopIdle?.();
    warmer.cancel();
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
      warmer.cancel();
    };
    el.addEventListener('scroll', note, { passive: true });
    return () => el.removeEventListener('scroll', note);
  });

  /** The first item whose tile reaches below the top of the scroller, read from the page as it is
   *  drawn now (an item is `display: contents`, so its tile is its first child). */
  function itemAtTop(): number | null {
    if (!host || !scroller) return null;
    const edge = scroller.getBoundingClientRect().top;
    for (const article of host.querySelectorAll<HTMLElement>('[data-feed-index]')) {
      const tile = article.firstElementChild;
      if (tile && tile.getBoundingClientRect().bottom > edge + 1) {
        return Number(article.dataset.feedIndex);
      }
    }
    return null;
  }

  // A new pack: the rows are made again from the same items, so the item that was at the top is
  // found again in the new rows and scrolled to. It is read before the page changes (the
  // virtualiser clamps the scroll as the rows change, and that is not the person scrolling); the
  // rows around it change height and are measured as they mount, so the position is set again a
  // frame later.
  let packSeen: Pack<T> | undefined;
  let anchorItem: number | null = null;
  $effect.pre(() => {
    const current = pack;
    const before = packSeen;
    packSeen = current;
    if (before === undefined || before === current) return;
    // A screen still at its top (the list's own top is below or at the screen's edge) has no item to
    // keep: scrolling to the first row would carry the title and filters above the list out of view.
    anchorItem = untrack(() =>
      scroller && scroller.scrollTop <= startMargin ? null : itemAtTop(),
    );
  });
  $effect(() => {
    void pack;
    const target = anchorItem;
    if (target === null) return;
    anchorItem = null;
    void tick().then(() => {
      const row = rowOfItem(rows, target);
      if (row >= 0) virt?.scrollToIndex(row, { align: 'start' });
      requestAnimationFrame(() => {
        if (row >= 0) virt?.scrollToIndex(row, { align: 'start' });
      });
    });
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
      if (feed.contains(e.relatedTarget as Node | null)) return;
      // Moving a row in the document takes the focus from it while Svelte renders, when no state may be
      // written; by the next microtask the focus is where it stays.
      queueMicrotask(() => {
        if (!feed.contains(document.activeElement)) focusedRow = null;
      });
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
      onscrollend={() => {
        capture();
        settle();
      }}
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
