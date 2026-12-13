<script lang="ts">
  /**
   * The timeline's scrubber: a thin bar beside the grid that stands for the whole library. Months
   * are labelled (the served `short_label`) wherever there is room and ticked where there is
   * not; when the library spans more than one year, each year's first mark is the year. Pressing
   * or dragging it jumps the grid there (only the month it lands on is read) and a bubble names
   * the month under the pointer. While the grid scrolls, the served label of the month at its top
   * shows beside the bar, then fades out. As a slider it takes the keyboard: arrows move a month,
   * Page Up and Page Down a year, Home and End the ends.
   *
   * Mark rules: a label only with a minimum distance from the previous one, a tick for a month
   * otherwise, and a position label that follows the scroll while it moves, so a bar of any
   * length stays readable. Written here; the design was read from the scrubber of the Immich web
   * app (AGPL-3.0, web/src/lib/components/timeline/Scrubber.svelte at a51a43856) and no code is
   * copied (see ATTRIBUTION.md).
   */
  import type { TimelineBucket } from '$contracts/ts/libraryWire';
  import { indexAt } from '$lib/library/timelineLayout';

  interface Props {
    buckets: TimelineBucket[];
    /** Where each month starts in the grid, plus its end. */
    offsets: number[];
    scrollTop: number;
    viewport: number;
    onscrollto: (y: number) => void;
  }
  let { buckets, offsets, scrollTop, viewport, onscrollto }: Props = $props();

  /** The key the server gives the bucket of photos with no capture time. */
  const UNDATED = 'undated';
  /** A label needs this much room below the previous one. */
  const LABEL_ROOM = 20;
  /** A tick needs this much room below the previous tick. */
  const TICK_ROOM = 5;
  /** The position label stays this long after the last scroll. */
  const POSITION_HOLD_MS = 1200;

  let height = $state(0);
  let dragging = $state(false);
  let pointerY = $state<number | null>(null);

  const total = $derived(offsets[offsets.length - 1] ?? 0);
  const maxScroll = $derived(Math.max(1, total - viewport));
  const toBar = (y: number): number => Math.min(1, y / maxScroll) * height;
  const toScroll = (barY: number): number =>
    Math.min(1, Math.max(0, barY / Math.max(1, height))) * maxScroll;
  const monthAt = (y: number): number => Math.max(0, indexAt(offsets, y + 1));

  const current = $derived(monthAt(scrollTop));
  const thumb = $derived(toBar(scrollTop));
  // The year is the first four characters of the served month key (`2019-06`). The wire's
  // `undated` bucket has no year: it keeps its place on the bar and in the keyboard walk, but
  // gets no mark. Where every month has room, each is labelled by its served short label;
  // otherwise only a year's first mark is labelled (the year). Every other mark is a tick.
  const marks = $derived.by(() => {
    const dated = buckets.filter((b) => b.key !== UNDATED);
    const manyYears = new Set(dated.map((b) => b.key.slice(0, 4))).size > 1;
    // Months are labelled all or none: only when the thinnest month still has room for its label.
    const ys = dated.map((_, i) => toBar(offsets[i]!));
    const labelMonths = ys.every((y, i) => i === 0 || y - ys[i - 1]! >= LABEL_ROOM);
    const out: { key: string; text: string | null; y: number }[] = [];
    let labelY = -Infinity;
    let tickY = -Infinity;
    dated.forEach((b, i) => {
      const y = ys[i]!;
      const year = b.key.slice(0, 4);
      const startsYear = i === 0 || dated[i - 1]!.key.slice(0, 4) !== year;
      const text = manyYears && startsYear ? year : labelMonths ? b.short_label : null;
      if (text && y - labelY >= LABEL_ROOM) {
        out.push({ key: b.key, text, y });
        labelY = y;
        tickY = y;
      } else if (y - tickY >= TICK_ROOM) {
        out.push({ key: b.key, text: null, y });
        tickY = y;
      }
    });
    return out;
  });

  // The position label shows while the grid scrolls and fades out a moment after it stops.
  let moving = $state(false);
  let lastTop: number | null = null;
  let holdTimer: ReturnType<typeof setTimeout> | undefined;
  $effect(() => {
    const top = scrollTop;
    const seen = lastTop;
    lastTop = top;
    if (seen === null || seen === top) return;
    moving = true;
    clearTimeout(holdTimer);
    holdTimer = setTimeout(() => (moving = false), POSITION_HOLD_MS);
  });
  $effect(() => () => clearTimeout(holdTimer));
  const bubble = $derived(
    pointerY === null
      ? null
      : { y: pointerY, label: buckets[monthAt(toScroll(pointerY))]?.label },
  );

  function barY(e: PointerEvent): number {
    return e.clientY - (e.currentTarget as HTMLElement).getBoundingClientRect().top;
  }
  function onpointerdown(e: PointerEvent): void {
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    dragging = true;
    pointerY = barY(e);
    onscrollto(toScroll(pointerY));
  }
  function onpointermove(e: PointerEvent): void {
    pointerY = barY(e);
    if (dragging) onscrollto(toScroll(pointerY));
  }
  function onpointerup(): void {
    dragging = false;
  }

  const KEY_STEP: Record<string, number> = {
    ArrowUp: -1,
    ArrowDown: 1,
    PageUp: -12,
    PageDown: 12,
  };
  function onkeydown(e: KeyboardEvent): void {
    let to: number | null = null;
    if (e.key in KEY_STEP) to = current + KEY_STEP[e.key]!;
    else if (e.key === 'Home') to = 0;
    else if (e.key === 'End') to = buckets.length - 1;
    if (to === null) return;
    e.preventDefault();
    e.stopPropagation();
    onscrollto(offsets[Math.min(buckets.length - 1, Math.max(0, to))]!);
  }
</script>

<div
  class="relative w-10 shrink-0 cursor-row-resize touch-none select-none md:w-14"
  role="slider"
  tabindex="0"
  aria-label="Jump to a date"
  aria-orientation="vertical"
  aria-valuemin={0}
  aria-valuemax={Math.max(0, buckets.length - 1)}
  aria-valuenow={current}
  aria-valuetext={buckets[current]?.label}
  title="Jump to a date"
  bind:clientHeight={height}
  {onpointerdown}
  {onpointermove}
  {onpointerup}
  onpointerleave={() => {
    if (!dragging) pointerY = null;
  }}
  {onkeydown}
  data-testid="timeline-scrubber"
>
  {#each marks as mark (mark.key)}
    {#if mark.text}
      <span
        class="absolute right-1.5 -translate-y-1/2 text-caption text-fg-2 tabular-nums md:right-3"
        style:top="{mark.y}px"
        data-testid="scrubber-mark"
      >
        {mark.text}
      </span>
    {:else}
      <span
        class="absolute right-1.5 h-px w-1.5 bg-fg-3 md:right-3"
        style:top="{mark.y}px"
        aria-hidden="true"
        data-testid="scrubber-tick"
      ></span>
    {/if}
  {/each}
  <span
    class="absolute left-0.5 h-6 w-1 -translate-y-1/2 rounded-full bg-accent"
    style:top="{Math.min(Math.max(thumb, 12), Math.max(12, height - 12))}px"
    aria-hidden="true"
    data-testid="scrubber-thumb"
  ></span>
  {#if bubble?.label}
    <span
      class="pointer-events-none absolute right-full mr-2 -translate-y-1/2 rounded-control bg-surface-3 px-2 py-1 text-meta whitespace-nowrap text-fg-1 shadow-e3"
      style:top="{bubble.y}px"
      data-testid="scrubber-bubble"
    >
      {bubble.label}
    </span>
  {/if}
  {#if buckets[current]}
    <span
      class="pointer-events-none absolute right-full mr-2 -translate-y-1/2 rounded-control bg-surface-3 px-2 py-1 text-meta whitespace-nowrap text-fg-1 shadow-e3 transition-opacity duration-300 motion-reduce:transition-none {moving &&
      !bubble
        ? 'opacity-100'
        : 'opacity-0'}"
      style:top="{Math.min(Math.max(thumb, 12), Math.max(12, height - 12))}px"
      aria-hidden="true"
      data-visible={moving && !bubble}
      data-testid="scrubber-position"
    >
      {buckets[current]!.label}
    </span>
  {/if}
</div>
