<script lang="ts">
  /**
   * The row that holds a grid's tile-size slider: right-aligned above the tiles and sticky, so the
   * slider is in reach however far the list has been scrolled (a control that scrolls away would
   * have to be found again, and focusing it would jump the list back to the top).
   */
  import TileSizeSlider from '$components/ui/TileSizeSlider.svelte';
  import type { TileFamily } from '$lib/library/tileLadder';

  let { family }: { family: TileFamily } = $props();
</script>

<div
  class="sticky top-0 z-20 mb-2 flex justify-end bg-surface-0/90 py-1 backdrop-blur-sm"
  data-testid="tile-size-bar"
>
  <TileSizeSlider {family} />
</div>
