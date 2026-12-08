<script lang="ts">
  /**
   * Photos added per day as a calendar heatmap: one column per week, one row per weekday, the
   * served day counts as the cell's strength. A day the server did not list had no photos.
   * Inline SVG is the chart (UX rule 2.4); each cell carries its day and count as a tooltip.
   */
  import ScrollRegion from '$components/ui/ScrollRegion.svelte';
  import type { StatisticsDay } from '$contracts/ts/libraryWire';
  import { formatDay } from '$lib/format/date';
  import { plural } from '$lib/format/plural';

  interface Props {
    days: StatisticsDay[];
    /** The last day drawn (a `YYYY-MM-DD`): the day the snapshot was computed. */
    endDay: string;
  }
  let { days, endDay }: Props = $props();

  const weeks = 53;
  const CELL = 11;
  const GAP = 3;
  const STEP = CELL + GAP;
  const DAY_MS = 86_400_000;

  const iso = (ms: number): string => new Date(ms).toISOString().slice(0, 10);
  const counts = $derived(new Map(days.map((d) => [d.day, d.photos])));
  const peak = $derived(Math.max(1, ...days.map((d) => d.photos)));

  const cells = $derived.by(() => {
    const [y, m, d] = endDay.split('-').map(Number);
    const end = Date.UTC(y, m - 1, d);
    const endWeekday = new Date(end).getUTCDay();
    const first = end - ((weeks - 1) * 7 + endWeekday) * DAY_MS;
    const out: { day: string; x: number; y: number; photos: number }[] = [];
    for (let i = 0; i <= (weeks - 1) * 7 + endWeekday; i += 1) {
      const day = iso(first + i * DAY_MS);
      out.push({
        day,
        x: Math.floor(i / 7) * STEP,
        y: (i % 7) * STEP,
        photos: counts.get(day) ?? 0,
      });
    }
    return out;
  });
  const width = weeks * STEP - GAP;
  const height = 7 * STEP - GAP;
  const total = $derived(days.reduce((sum, d) => sum + d.photos, 0));
</script>

<ScrollRegion label="Photos added per day" data-testid="upload-heatmap">
  <svg
    viewBox="0 0 {width} {height}"
    class="min-w-160 w-full"
    role="img"
    aria-label="Photos added per day: {plural(total, 'photo')} in the last {plural(
      days.length,
      'day',
    )} that had any"
  >
    {#each cells as c (c.day)}
      <rect
        x={c.x}
        y={c.y}
        width={CELL}
        height={CELL}
        rx="2"
        class={c.photos > 0 ? 'fill-accent' : 'fill-surface-2'}
        fill-opacity={c.photos > 0 ? 0.25 + 0.75 * (c.photos / peak) : 1}
        data-day={c.day}
      >
        <title>{formatDay(c.day)}: {plural(c.photos, 'photo')}</title>
      </rect>
    {/each}
  </svg>
</ScrollRegion>
<p class="mt-2 text-meta text-fg-3" data-testid="heatmap-legend">
  {#if days.length === 0}
    No photos were added in the last year.
  {:else}
    Each square is one day, the last year; a stronger blue is more photos added, up to {plural(
      peak,
      'photo',
    )} in a day.
  {/if}
</p>
