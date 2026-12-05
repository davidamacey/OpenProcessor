<script lang="ts">
  import VirtualList, { type KeptList } from '$components/ui/VirtualList.svelte';
  import { gridPack, listPack } from '$lib/virtual/pack';

  interface Props {
    count: number;
    grid?: boolean;
    busy?: boolean;
    total?: number;
    kept?: KeptList;
    onlist?: (list: VirtualList<number>) => void;
  }
  let { count, grid = false, busy = false, total = 0, kept, onlist }: Props = $props();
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
    pack={grid ? gridPack({ min: 190, gap: 10 }) : listPack}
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
