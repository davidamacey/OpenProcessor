<script lang="ts">
  import VirtualList, { type KeptList } from '$components/ui/VirtualList.svelte';
  import { gridPack, listPack } from '$lib/virtual/pack';
  import type { WarmPicture } from '$lib/virtual/warm';

  interface Props {
    count: number;
    grid?: boolean;
    busy?: boolean;
    total?: number;
    kept?: KeptList;
    /** The narrowest a tile may be when `grid`; moved by a test the way the slider moves it. */
    min?: number;
    warm?: (n: number, box: { width: number } | undefined) => WarmPicture | null;
    onlist?: (list: VirtualList<number>) => void;
  }
  let {
    count,
    grid = false,
    busy = false,
    total = 0,
    kept,
    min = 190,
    warm,
    onlist,
  }: Props = $props();
  const pack = $derived(grid ? gridPack<number>({ min, gap: 10 }) : listPack);
  const items = $derived(Array.from({ length: count }, (_, i) => i));
  let list = $state<VirtualList<number>>();
  $effect(() => {
    if (list) onlist?.(list);
  });
</script>

<div data-testid="scroller" style="overflow-y: auto; height: 600px">
  <VirtualList
    bind:this={list}
    {items}
    itemKey={(n) => `n${n}`}
    label="Numbers"
    {pack}
    {warm}
    {total}
    unknown={total === 0}
    {busy}
    {kept}
    columnGap={10}
    rowGap={10}
    testid="feed"
  >
    {#snippet item(n)}
      <button type="button" data-n={n} class="block" data-testid="cell">Item {n}</button>
    {/snippet}
  </VirtualList>
</div>
