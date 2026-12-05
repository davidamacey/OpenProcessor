<script lang="ts">
  /**
   * The row that holds a grid's tile-size slider: right-aligned above the tiles and sticky, so the
   * slider is in reach however far the list has been scrolled (a control that scrolls away would
   * have to be found again, and focusing it would jump the list back to the top).
   * `reserve` leaves the slider out and keeps the row's height, for a loading state that stands
   * where the grid will be, so the tiles do not drop when the list arrives.
   */
  import TileSizeSlider from '$components/ui/TileSizeSlider.svelte';
  import type { TileFamily } from '$lib/library/tileLadder';

  let {
    family,
    reserve = false,
    persist = true,
  }: { family: TileFamily; reserve?: boolean; persist?: boolean } = $props();
</script>

<div
  class="sticky top-0 z-20 mb-2 flex justify-end bg-surface-0/90 py-1 backdrop-blur-sm"
  data-testid={reserve ? 'tile-size-bar-reserved' : 'tile-size-bar'}
  aria-hidden={reserve ? 'true' : undefined}
>
  {#if reserve}
    <div class="h-6 touch:h-11"></div>
  {:else}
    <TileSizeSlider {family} {persist} />
  {/if}
</div>
