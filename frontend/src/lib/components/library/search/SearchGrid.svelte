<script lang="ts" generics="T extends PhotoTile">
  /**
   * Search results as one justified grid (the rows of the timeline's months, from
   * `timelineLayout.ts`), best match first. Every tile is drawn by the caller in its box, so the
   * tile, its selection and its badges are the timeline's own.
   */
  import type { Snippet } from 'svelte';
  import type { PhotoTile } from '$contracts/ts/libraryWire';
  import { layoutPhotos, rowHeightFor, type Box } from '$lib/library/timelineLayout';

  interface Props {
    photos: readonly T[];
    tile: Snippet<[T, Box]>;
  }
  let { photos, tile }: Props = $props();

  let width = $state(0);
  const geometry = $derived(
    width > 0
      ? layoutPhotos(
          photos.map((p) => p.aspect),
          width,
          rowHeightFor(width),
        )
      : { height: 0, boxes: [] },
  );
</script>

<div
  class="relative"
  style:height="{geometry.height}px"
  bind:clientWidth={width}
  data-testid="search-grid"
>
  {#each photos as photo, i (photo.image_id)}
    {#if geometry.boxes[i]}
      {@render tile(photo, geometry.boxes[i])}
    {/if}
  {/each}
</div>
