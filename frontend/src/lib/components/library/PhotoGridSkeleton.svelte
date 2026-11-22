<script lang="ts">
  /**
   * The loading state of every photo grid: it draws the real layout, month headings (a title
   * bar and a count bar) over justified rows of tiles of mixed widths, so nothing jumps when
   * the photos arrive. Announced once as "Loading"; the bars are hidden from assistive tech.
   * The pulse stops under prefers-reduced-motion (app.css). `headings={false}` is for a grid
   * with no month headings (the trash).
   */
  interface Props {
    /** How many month sections to draw. */
    sections?: number;
    headings?: boolean;
  }
  let { sections = 2, headings = true }: Props = $props();

  /** The relative width of each tile in a row; every row fills the line, like the real grid. */
  const ROWS: number[][] = [
    [3, 2, 4],
    [2, 3, 2, 3],
    [4, 3, 2],
  ];
</script>

<div role="status" aria-label="Loading" class="animate-pulse" data-testid="grid-skeleton">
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
</div>
