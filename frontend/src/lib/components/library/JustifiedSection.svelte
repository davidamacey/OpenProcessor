<script lang="ts">
  /**
   * One month of the timeline at its laid-out place: the heading (the served label and count)
   * and the tiles `PhotoGrid` chose, or placeholder tiles while the month loads, or the served
   * failure with a retry.
   */
  import type { Snippet } from 'svelte';
  import type { MomentTile as Tile, TimelineBucket } from '$contracts/ts/libraryWire';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import { plural } from '$lib/format/plural';
  import { SECTION_HEADER, type Box } from '$lib/library/timelineLayout';
  import type { SectionView } from '$components/library/PhotoGrid.svelte';

  interface Props {
    view: SectionView;
    left: number;
    onretry: () => void;
    tile: Snippet<[Tile, Box, string]>;
    /** Acts on the whole month, beside its heading. */
    monthActions?: Snippet<[TimelineBucket]>;
  }
  let { view, left, onretry, tile, monthActions }: Props = $props();

  const photos = $derived(view.section?.status === 'ready' ? view.section.photos : null);
</script>

<section
  class="absolute inset-x-0"
  style:top="{view.top}px"
  style:height="{view.height}px"
  aria-labelledby="month-{view.bucket.key}"
  data-testid="timeline-section"
  data-bucket={view.bucket.key}
>
  <header
    class="flex items-end justify-between gap-2 pb-2"
    style:height="{SECTION_HEADER}px"
    style:padding-left="{left}px"
    style:padding-right="{left}px"
  >
    <h2 id="month-{view.bucket.key}" class="text-title font-semibold text-fg-1">
      {view.bucket.label}
      <span class="ml-1 text-meta font-normal text-fg-2 tabular-nums">
        {plural(view.bucket.count, view.bucket.noun)}
      </span>
    </h2>
    {@render monthActions?.(view.bucket)}
  </header>
  <div class="absolute inset-x-0" style:top="{SECTION_HEADER}px" style:left="{left}px">
    {#if view.section?.status === 'failed'}
      <div class="pr-4">
        <ErrorState
          title="This month did not load"
          error={view.section.error}
          {onretry}
        />
      </div>
    {:else}
      {#each view.boxes as { box, index } (index)}
        {#if photos}
          {@render tile(photos[index]!, box, view.bucket.key)}
        {:else}
          <div
            class="absolute animate-pulse rounded-chip bg-surface-2"
            style:top="{box.top}px"
            style:left="{box.left}px"
            style:width="{box.width}px"
            style:height="{box.height}px"
            aria-hidden="true"
            data-testid="tile-placeholder"
          ></div>
        {/if}
      {/each}
    {/if}
  </div>
</section>
