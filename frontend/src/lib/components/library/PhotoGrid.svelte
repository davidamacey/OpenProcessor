<script lang="ts">
  /**
   * The timeline grid: one scrolling column of months, every month and tile absolutely placed
   * from `timelineLayout.ts`. Only the months and tiles that meet the screen (plus half a screen
   * either side) are in the page, at most `MAX_TILES` tiles. A month's photos are asked for when
   * it comes within a screen and a half; until they arrive it holds its estimated height with
   * placeholder tiles. When a month above the screen changes height, the scroll moves by the
   * same amount, so what is on screen never jumps (`overflow-anchor: none` keeps the browser's
   * own anchoring from adding a second move).
   */
  import type { Snippet } from 'svelte';
  import type { PhotoTile as Tile, TimelineBucket } from '$contracts/ts/libraryWire';
  import type { TimelineSection } from '$lib/library/timelineStore.svelte';
  import type { TimelineStore } from '$lib/library/timelineStore.svelte';
  import {
    SECTION_HEADER,
    anchorShift,
    boxRange,
    createLayoutCache,
    estimateBodyHeight,
    estimateBoxes,
    indexAt,
    offsetsOf,
    rowHeightFor,
    sectionHeight,
    type Box,
  } from '$lib/library/timelineLayout';
  import JustifiedSection from './JustifiedSection.svelte';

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
    /** Draws one photo's tile in its box. */
    tile: Snippet<[Tile, Box]>;
    /** The scroller, for the scrubber and the keyboard. */
    scroller?: HTMLDivElement | null;
    /** The months laid out, for the scrubber. */
    offsets?: number[];
  }
  let {
    store,
    tile,
    scroller = $bindable(null),
    offsets = $bindable([]),
  }: Props = $props();

  /** The most tiles the page holds at once. */
  const MAX_TILES = 600;

  let width = $state(0);
  let viewport = $state(0);
  let scrollTop = $state(0);

  // The same side margin as the page title above the grid (`px-3 md:px-4`).
  const sidePad = $derived(width < 768 ? 12 : 16);
  const inner = $derived(Math.max(0, width - 2 * sidePad));
  const rowHeight = $derived(rowHeightFor(inner));

  const layoutCache = createLayoutCache();
  const geometry = (key: string, photos: Tile[]) => layoutCache(key, photos, inner);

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
</script>

<div
  bind:this={scroller}
  bind:clientHeight={viewport}
  class="relative min-h-0 flex-1 overflow-y-auto [overflow-anchor:none]"
  onscroll={() => (scrollTop = scroller?.scrollTop ?? 0)}
  data-testid="timeline-grid"
>
  <div bind:clientWidth={width} class="relative" style:height="{total}px">
    {#each views as view (view.bucket.key)}
      <JustifiedSection
        {view}
        left={sidePad}
        onretry={() => store.retry(view.bucket.key)}
        {tile}
      />
    {/each}
  </div>
</div>
