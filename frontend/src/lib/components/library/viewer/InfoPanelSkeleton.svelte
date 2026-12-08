<script lang="ts">
  /**
   * The info panel while the photo loads: the section headings of the real panel as bars with a
   * line or two under each, so the panel does not jump when the details arrive. Announced once
   * as "Loading".
   */
  const SECTIONS = [2, 1, 1, 3, 1, 2, 1, 1, 1];
</script>

<div
  role="status"
  aria-label="Loading"
  class="flex animate-pulse flex-col divide-y divide-line"
  data-testid="info-skeleton"
>
  {#each SECTIONS as lines, i (i)}
    <div class="px-4 py-3" aria-hidden="true">
      <div
        class="mb-2 h-4 w-28 rounded-chip bg-surface-3"
        data-testid="info-skeleton-heading"
      ></div>
      {#each Array.from({ length: lines }, (_, j) => j) as j (j)}
        <div
          class="mt-1.5 h-3.5 rounded-chip bg-surface-2 {j === 0 ? 'w-3/4' : 'w-1/2'}"
        ></div>
      {/each}
    </div>
  {/each}
</div>
