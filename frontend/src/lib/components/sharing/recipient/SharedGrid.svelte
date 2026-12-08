<script
  lang="ts"
  generics="P extends { image_id: string; width: number; height: number }"
>
  /**
   * Shared photos as one justified grid, in the order the server served them (the rows of the
   * timeline's months, from `timelineLayout.ts`). The caller draws each tile in its box.
   */
  import type { Snippet } from 'svelte';
  import { layoutPhotos, rowHeightFor, type Box } from '$lib/library/timelineLayout';
  import { tileSizeStore } from '$lib/library/tileSize.svelte';

  interface Props {
    photos: readonly P[];
    tile: Snippet<[P, Box, number]>;
    label: string;
  }
  let { photos, tile, label }: Props = $props();

  let width = $state(0);
  const geometry = $derived(
    width > 0
      ? layoutPhotos(
          photos.map((p) => (p.height > 0 ? p.width / p.height : 1)),
          width,
          tileSizeStore.px('timeline', rowHeightFor(width)),
        )
      : { height: 0, boxes: [] },
  );
</script>

<div
  class="relative"
  style:height="{geometry.height}px"
  bind:clientWidth={width}
  role="list"
  aria-label={label}
  data-testid="shared-grid"
>
  {#each photos as photo, i (photo.image_id)}
    {#if geometry.boxes[i]}
      {@render tile(photo, geometry.boxes[i]!, i)}
    {/if}
  {/each}
</div>
