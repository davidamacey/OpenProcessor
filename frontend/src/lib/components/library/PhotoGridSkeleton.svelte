<script lang="ts">
  /**
   * The loading state of every photo grid: it draws the real layout, month headings (a title
   * bar and a count bar) over justified rows of tiles of mixed widths, so nothing jumps when
   * the photos arrive. Announced once as "Loading"; the bars are hidden from assistive tech.
   * The pulse stops under prefers-reduced-motion (app.css). `headings={false}` is for a grid
   * with no month headings (the trash). `layout` matches the grid that follows: `justified`
   * rows (the timeline), `squares` with a caption strip (the trash) or group `cards` with a
   * count line (duplicates), laid out in the same columns as the real grid.
   */
  interface Props {
    /** How many month sections to draw. */
    sections?: number;
    headings?: boolean;
    layout?: 'justified' | 'squares' | 'cards';
  }
  let { sections = 2, headings = true, layout = 'justified' }: Props = $props();

  const TILES = 10;

  /** The relative width of each tile in a row; every row fills the line, like the real grid. */
  const ROWS: number[][] = [
    [3, 2, 4],
    [2, 3, 2, 3],
    [4, 3, 2],
  ];
</script>

<div role="status" aria-label="Loading" class="animate-pulse" data-testid="grid-skeleton">
  {#if layout === 'squares'}
    <ul
      aria-hidden="true"
      class="grid grid-cols-2 gap-2 md:grid-cols-5"
      data-testid="grid-skeleton-grid"
    >
      {#each Array.from({ length: TILES }, (_, i) => i) as i (i)}
        <li class="overflow-hidden rounded-card" data-testid="grid-skeleton-tile">
          <div class="aspect-square w-full bg-surface-2"></div>
          <span
            class="block bg-surface-1 px-2 py-1 text-meta"
            data-testid="grid-skeleton-caption"
          >
            <span class="inline-block h-3 w-16 rounded-chip bg-surface-2"></span>
          </span>
        </li>
      {/each}
    </ul>
  {:else if layout === 'cards'}
    <ul
      aria-hidden="true"
      class="grid grid-cols-2 gap-4 md:grid-cols-5"
      data-testid="grid-skeleton-grid"
    >
      {#each Array.from({ length: TILES }, (_, i) => i) as i (i)}
        <li class="flex flex-col gap-2" data-testid="grid-skeleton-tile">
          <div class="aspect-square w-full rounded-card bg-surface-2"></div>
          <span class="block text-body" data-testid="grid-skeleton-caption">
            <span class="inline-block h-3.5 w-16 rounded-chip bg-surface-2"></span>
          </span>
        </li>
      {/each}
    </ul>
  {:else}
    {#each Array.from({ length: sections }, (_, i) => i) as section (section)}
      <div aria-hidden="true" class="pb-4">
        {#if headings}
          <div class="flex h-12 items-end gap-2 pb-2" data-testid="grid-skeleton-heading">
            <div class="h-5 w-32 rounded-chip bg-surface-2"></div>
            <div class="h-3.5 w-16 rounded-chip bg-surface-2"></div>
          </div>
        {/if}
        {#each ROWS as row, r (r)}
          <div class="mb-1 flex gap-1" data-testid="grid-skeleton-row">
            {#each row as grow, t (t)}
              <div
                class="h-24 min-w-0 rounded-chip bg-surface-2 md:h-36"
                style:flex="{grow} 1 0"
              ></div>
            {/each}
          </div>
        {/each}
      </div>
    {/each}
  {/if}
</div>
