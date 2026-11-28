<script lang="ts">
  /**
   * The timeline's scrubber: a thin bar beside the grid that stands for the whole library, years
   * marked where they start. Pressing or dragging it jumps the grid there (only the month it
   * lands on is read) and a bubble names the month under the pointer. As a slider it takes the
   * keyboard: arrows move a month, Page Up and Page Down a year, Home and End the ends.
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
  /** A year label needs this much room above the next one. */
  const LABEL_ROOM = 20;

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
  // gets no mark.
  const years = $derived.by(() => {
    const out: { year: string; y: number }[] = [];
    buckets.forEach((b, i) => {
      if (b.key === UNDATED) return;
      const year = b.key.slice(0, 4);
      if (i > 0 && buckets[i - 1]!.key.slice(0, 4) === year) return;
      const y = toBar(offsets[i]!);
      if (out.length === 0 || y - out[out.length - 1]!.y >= LABEL_ROOM)
        out.push({ year, y });
    });
    return out;
  });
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
  {#each years as mark (mark.year)}
    <span
      class="absolute right-1.5 -translate-y-1/2 text-caption text-fg-2 tabular-nums md:right-3"
      style:top="{mark.y}px"
    >
      {mark.year}
    </span>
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
</div>
