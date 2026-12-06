<script lang="ts">
  /**
   * The timeline grid: one scrolling column of months, every month and tile absolutely placed
   * from `timelineLayout.ts`. Only the months and tiles that meet the screen (plus half a screen
   * either side) are in the page, at most `MAX_TILES` tiles. A month's photos are asked for when
   * it comes within a screen and a half; until they arrive it holds its estimated height with
   * placeholder tiles. When a month above the screen changes height, the scroll moves by the
   * same amount, so what is on screen never jumps (`overflow-anchor: none` keeps the browser's
   * own anchoring from adding a second move). The arrow keys (`library.move_*`) move the focus
   * from photo to photo and keep it on screen; with Shift (`library.extend_*`) they also extend
   * the selection (`onextend`). The row height is the width's own scaled by the person's tile
   * size (the `timeline` family); when it changes, every month is laid out again in place and the
   * photo that was at the top of the screen is put back at the top.
   */
  import { onDestroy, untrack, type Snippet } from 'svelte';
  import { restoreScroll } from '$lib/actions/restoreScroll';
  import { nearestInRow, neighbourId, type TileRect } from '$lib/library/gridKeys';
  import type { PhotoRef } from '$lib/library/librarySelection.svelte';
  import { pictureSet } from '$lib/library/thumbnailSet';
  import { tileSizeStore } from '$lib/library/tileSize.svelte';
  import { PictureWarmer, whenIdle, type WarmPicture } from '$lib/virtual/warm';
  import { keyboardStore } from '$stores/keyboard.svelte';
  import type { MomentTile as Tile, TimelineBucket } from '$contracts/ts/libraryWire';
  import type { TimelineSection } from '$lib/library/timelineStore.svelte';
  import type { TimelineStore } from '$lib/library/timelineStore.svelte';
  import {
    SECTION_HEADER,
    anchorScrollTop,
    anchorShift,
    boxRange,
    createLayoutCache,
    estimateBodyHeight,
    estimateBox,
    estimateBoxes,
    indexAt,
    offsetsOf,
    rowHeightFor,
    sectionHeight,
    type Box,
  } from '$lib/library/timelineLayout';
  import JustifiedSection from '$components/library/JustifiedSection.svelte';

  /** One month as the grid draws it. */
  export interface SectionView {
    bucket: TimelineBucket;
    section: TimelineSection | undefined;
    top: number;
    height: number;
    /** Tiles (a loaded month) or placeholders (not loaded) that meet the screen, in body
     *  coordinates, each with the index of its photo in the month. */
    boxes: { box: Box; index: number }[];
  }

  interface Props {
    store: TimelineStore;
    /** Draws one photo's tile in its box; the third value is its month's key. */
    tile: Snippet<[Tile, Box, string]>;
    /** Acts on a whole month, beside its heading. */
    monthActions?: Snippet<[TimelineBucket]>;
    /** Shift and an arrow moved the focus from one photo to the next. */
    onextend?: (from: PhotoRef, to: PhotoRef) => void;
    /** Room under the last month (for a bar over the bottom of the screen). */
    endSpace?: number;
    /** The scroller, for the scrubber. */
    scroller?: HTMLDivElement | null;
    /** The months laid out, the scroll position and the scroller's height, for the scrubber. */
    offsets?: number[];
    scrollTop?: number;
    viewport?: number;
    /** Scroll to this photo once its month is in (the viewer closed): by photo and month, not
     *  by pixels, because the heights above it change as months load. `offset` is where its
     *  tile stood below the top of the screen; null puts it in the middle. */
    restore?: { imageId: string; month: string; offset: number | null } | null;
    /** Where the grid was scrolled to on the last visit to this list; applied once the months are
     *  laid out (`restoreScroll`), unless a `restore` photo is placed. */
    initialScrollTop?: number | null;
    /** The scroll to `restore` is done, or cannot be (the photo or its month is gone). */
    onrestored?: () => void;
  }
  let {
    store,
    tile,
    monthActions,
    onextend,
    restore = null,
    initialScrollTop = null,
    onrestored,
    endSpace = 0,
    scroller = $bindable(null),
    offsets = $bindable([]),
    scrollTop = $bindable(0),
    viewport = $bindable(0),
  }: Props = $props();

  /** The most tiles the page holds at once. */
  const MAX_TILES = 600;

  let width = $state(0);

  // The same side margin as the page title above the grid (the PageShell gutter: `px-4 md:px-gutter`).
  const sidePad = $derived(width < 768 ? 16 : 24);
  const inner = $derived(Math.max(0, width - 2 * sidePad));
  const rowHeight = $derived(tileSizeStore.px('timeline', rowHeightFor(inner)));

  const layoutCache = createLayoutCache();
  const geometry = (key: string, photos: Tile[]) =>
    layoutCache(key, photos, inner, rowHeight);

  const bodies = $derived(
    store.buckets.map((b) => {
      const s = store.sections[b.key];
      return s?.status === 'ready'
        ? geometry(b.key, s.photos).height
        : estimateBodyHeight(b.count, inner, rowHeight);
    }),
  );
  const laidOut = $derived(offsetsOf(bodies.map(sectionHeight)));
  $effect.pre(() => {
    offsets = laidOut;
  });
  const total = $derived(laidOut[laidOut.length - 1] ?? 0);

  function range(top: number, bottom: number): number[] {
    if (store.buckets.length === 0) return [];
    const first = indexAt(laidOut, Math.max(0, top));
    const last = indexAt(laidOut, Math.max(0, bottom));
    return Array.from({ length: last - first + 1 }, (_, i) => first + i);
  }

  const views = $derived.by((): SectionView[] => {
    const top = scrollTop - viewport / 2;
    const bottom = scrollTop + viewport * 1.5;
    let budget = MAX_TILES;
    return range(top, bottom).map((i) => {
      const bucket = store.buckets[i]!;
      const section = store.sections[bucket.key];
      const bodyTop = top - laidOut[i]! - SECTION_HEADER;
      const bodyBottom = bottom - laidOut[i]! - SECTION_HEADER;
      let boxes: SectionView['boxes'] = [];
      if (section?.status === 'ready') {
        const geo = geometry(bucket.key, section.photos);
        const [start, end] = boxRange(geo.boxes, bodyTop, bodyBottom);
        boxes = geo.boxes
          .slice(start, Math.min(end, start + budget))
          .map((box, k) => ({ box, index: start + k }));
      } else if (section?.status !== 'failed') {
        boxes = estimateBoxes(bucket.count, inner, rowHeight, bodyTop, bodyBottom)
          .slice(0, budget)
          .map((box, index) => ({ box, index }));
      }
      budget -= boxes.length;
      return {
        bucket,
        section,
        top: laidOut[i]!,
        height: laidOut[i + 1]! - laidOut[i]!,
        boxes,
      };
    });
  });

  // Months within a screen and a half are asked for; the store skips the ones it has.
  $effect(() => {
    for (const i of range(scrollTop - viewport * 1.5, scrollTop + viewport * 2.5)) {
      store.ensure(store.buckets[i]!.key);
    }
  });

  // At rest, the pictures of the screen after the next (the months within a screen and a half
  // are already drawn with lazy pictures) are loaded into the browser's cache while it is idle;
  // a scroll drops them (`PictureWarmer`).
  const warmer = new PictureWarmer();
  let stopIdle: (() => void) | null = null;
  function ahead(from: number, to: number): WarmPicture[] {
    const out: WarmPicture[] = [];
    for (const i of range(from, to)) {
      const bucket = store.buckets[i]!;
      const section = store.sections[bucket.key];
      if (section?.status !== 'ready') continue;
      const geo = geometry(bucket.key, section.photos);
      const [first, last] = boxRange(
        geo.boxes,
        from - laidOut[i]! - SECTION_HEADER,
        to - laidOut[i]! - SECTION_HEADER,
      );
      for (let k = first; k < last; k++) {
        const photo = section.photos[k]!;
        out.push(pictureSet(photo.thumbnail_url, photo.aspect, geo.boxes[k]!.width));
      }
    }
    return out;
  }
  $effect(() => {
    const top = scrollTop;
    const screen = viewport;
    warmer.cancel();
    stopIdle?.();
    if (screen === 0) return;
    stopIdle = whenIdle(() =>
      untrack(() => warmer.warm(ahead(top + screen * 1.5, top + screen * 2.5))),
    );
  });
  onDestroy(() => {
    stopIdle?.();
    warmer.cancel();
  });

  let previous: number[] = [];
  $effect(() => {
    const next = laidOut;
    const shift = scroller ? anchorShift(previous, next, scroller.scrollTop) : 0;
    previous = next;
    if (shift !== 0 && scroller) {
      scroller.scrollTop += shift;
      scrollTop = scroller.scrollTop;
    }
  });

  // The photo at the top of the screen, kept as the person scrolls, so a new tile size (or width)
  // can put it back there. `tileHeight` is the row height it was recorded at.
  let topPhoto: { month: string; index: number; offset: number } | null = null;
  let tileHeight = untrack(() => rowHeight);
  $effect(() => {
    const height = rowHeight;
    const shown = views;
    const el = scroller;
    if (height === tileHeight) {
      topPhoto = null;
      for (const view of shown) {
        const first = view.boxes.find(
          ({ box }) => view.top + SECTION_HEADER + box.top + box.height > scrollTop,
        );
        if (first) {
          topPhoto = {
            month: view.bucket.key,
            index: first.index,
            offset: view.top + SECTION_HEADER + first.box.top - scrollTop,
          };
          break;
        }
      }
      return;
    }
    tileHeight = height;
    const target = topPhoto;
    if (!el || !target) return;
    untrack(() => {
      const i = store.buckets.findIndex((b) => b.key === target.month);
      if (i < 0) return;
      const section = store.sections[target.month];
      const box =
        section?.status === 'ready'
          ? geometry(target.month, section.photos).boxes[target.index]
          : estimateBox(store.buckets[i]!.count, inner, height, target.index);
      if (!box) return;
      el.scrollTop = anchorScrollTop(
        laidOut[i]!,
        box,
        viewport,
        total + endSpace,
        target.offset,
      );
      scrollTop = el.scrollTop;
    });
  });

  // Restoring: first jump to the photo's month, which asks for its photos; once they are in,
  // place the tile exactly. Later height changes above are the anchor effect's.
  let jumped = false;
  $effect(() => {
    const target = restore;
    if (!target) {
      jumped = false;
      return;
    }
    if (!scroller || viewport === 0 || width === 0) return;
    const el = scroller;
    const i = store.buckets.findIndex((b) => b.key === target.month);
    const section = store.sections[target.month];
    if (i < 0 || section?.status === 'failed') {
      onrestored?.();
      return;
    }
    if (section?.status !== 'ready') {
      untrack(() => {
        store.ensure(target.month);
        if (!jumped) {
          jumped = true;
          el.scrollTop = laidOut[i]!;
          scrollTop = el.scrollTop;
        }
      });
      return;
    }
    const index = section.photos.findIndex((p) => p.image_id === target.imageId);
    const box =
      index < 0 ? undefined : geometry(target.month, section.photos).boxes[index];
    if (box) {
      el.scrollTop = anchorScrollTop(
        laidOut[i]!,
        box,
        viewport,
        total + endSpace,
        target.offset,
      );
      scrollTop = el.scrollTop;
    }
    onrestored?.();
  });

  function refOf(el: Element | null): PhotoRef | null {
    const tile = el?.closest<HTMLElement>('[data-image-id]');
    return tile ? { id: tile.dataset.imageId!, month: tile.dataset.month! } : null;
  }

  function tileEl(id: string): HTMLElement | null {
    return (
      scroller?.querySelector<HTMLElement>(`[data-image-id="${CSS.escape(id)}"]`) ?? null
    );
  }

  function focusTile(el: HTMLElement | null): void {
    el?.focus({ preventScroll: true });
    el?.scrollIntoView({ block: 'nearest' });
  }

  /** Moves the focus one photo; false (the key is not used) when the focus is elsewhere. */
  function move(dir: 'left' | 'right' | 'up' | 'down'): boolean {
    const active = document.activeElement;
    const inGrid = !!scroller && !!active && scroller.contains(active);
    if (!inGrid && active !== document.body) return false;
    const from = (active as HTMLElement | null)?.closest<HTMLElement>('[data-image-id]');
    if (!from) {
      focusTile(scroller?.querySelector<HTMLElement>('[data-image-id]') ?? null);
      return true;
    }
    const id = from.dataset.imageId!;
    if (dir === 'left' || dir === 'right') {
      const next = neighbourId(store.loadedIds(), id, dir === 'right' ? 1 : -1);
      focusTile(next ? tileEl(next) : null);
      return true;
    }
    const rects: TileRect[] = Array.from(
      scroller!.querySelectorAll<HTMLElement>('[data-image-id]'),
      (el) => {
        const r = el.getBoundingClientRect();
        return {
          id: el.dataset.imageId!,
          top: r.top,
          left: r.left,
          width: r.width,
          height: r.height,
        };
      },
    );
    const here = rects.find((r) => r.id === id)!;
    const next = nearestInRow(here, rects, dir);
    focusTile(next ? tileEl(next) : null);
    return true;
  }

  function extend(dir: 'left' | 'right' | 'up' | 'down'): boolean {
    const from = refOf(document.activeElement);
    if (!move(dir)) return false;
    const to = refOf(document.activeElement);
    if (from && to && to.id !== from.id) onextend?.(from, to);
    return true;
  }

  $effect(() => {
    const offs = (['left', 'right', 'up', 'down'] as const).flatMap((dir) => [
      keyboardStore.registerAction(`library.move_${dir}`, () => move(dir), 'library'),
      keyboardStore.registerAction(`library.extend_${dir}`, () => extend(dir), 'library'),
    ]);
    return () => offs.forEach((off) => off());
  });
</script>

<div
  bind:this={scroller}
  bind:clientHeight={viewport}
  class="relative min-h-0 flex-1 overflow-y-auto [overflow-anchor:none]"
  onscroll={() => (scrollTop = scroller?.scrollTop ?? 0)}
  use:restoreScroll={{ top: initialScrollTop, ready: viewport > 0 && width > 0 }}
  data-testid="timeline-grid"
>
  <div bind:clientWidth={width} class="relative" style:height="{total + endSpace}px">
    {#each views as view (view.bucket.key)}
      <JustifiedSection
        {view}
        left={sidePad}
        onretry={() => store.retry(view.bucket.key)}
        {tile}
        {monthActions}
      />
    {/each}
  </div>
</div>
