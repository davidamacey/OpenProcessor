<script lang="ts">
  /**
   * What the focus overlay says in words, outside the photo so it stays in view at any zoom: the served
   * cause of a soft photo and the legend of the colour scale, soft to sharp. No wording of its own.
   */
  import type { FocusMap } from '$contracts/ts/libraryWire';

  interface Props {
    map: FocusMap;
  }
  let { map }: Props = $props();
</script>

<div
  class="absolute right-3 bottom-3 flex max-w-80 flex-col gap-1 rounded-chip bg-surface-3 px-2 py-1.5 text-meta text-fg-1"
  role="status"
  data-testid="focus-readout"
>
  {#if map.cause}
    <p data-testid="focus-cause">{map.cause.sentence}</p>
  {/if}
  <div class="flex items-center gap-2 text-caption text-fg-2">
    <span>{map.legend.soft}</span>
    <span
      class="h-1.5 w-16 rounded-chip"
      style="background: linear-gradient(to right, var(--color-danger), var(--color-success))"
      aria-hidden="true"
    ></span>
    <span>{map.legend.sharp}</span>
  </div>
</div>
