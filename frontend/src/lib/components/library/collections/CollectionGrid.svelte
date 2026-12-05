<script lang="ts" generics="T">
  /**
   * The grid of collection cards a list screen shows, with its loading skeleton of the same
   * layout. Given `items`, the cards are drawn by `card` and only the rows near the screen are in
   * the page (`VirtualList`); otherwise the cards come in as `children`. The narrowest a card may
   * be follows the person's tile-size slider (the `collections` family).
   */
  import type { Snippet } from 'svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import TileSizeBar from '$components/ui/TileSizeBar.svelte';
  import VirtualList, { type KeptList } from '$components/ui/VirtualList.svelte';
  import { tileSizeStore } from '$lib/library/tileSize.svelte';
  import { gridPack } from '$lib/virtual/pack';

  interface Props {
    loading?: boolean;
    children?: Snippet;
    items?: readonly T[];
    itemKey?: (item: T) => string;
    card?: Snippet<[item: T]>;
    /** The feed's accessible name. */
    label?: string;
    /** The served total, with its two flags; the whole list when it is all loaded. */
    total?: number;
    capped?: boolean;
    unknown?: boolean;
    busy?: boolean;
    kept?: KeptList;
  }
  let {
    loading = false,
    children,
    items,
    itemKey,
    card,
    label = 'Collections',
    total,
    capped = false,
    unknown = false,
    busy = false,
    kept,
  }: Props = $props();

  /** Cards at least this wide, as many to a row as the pane holds. */
  const CARD_WIDTH = 180;
  const pack = $derived(
    gridPack<unknown>({ min: tileSizeStore.px('collections', CARD_WIDTH), gap: 16 }),
  );
</script>

{#if items && itemKey && card && !loading}
  <TileSizeBar family="collections" />
  <VirtualList
    {items}
    {itemKey}
    {pack}
    columnGap={16}
    rowGap={16}
    {label}
    total={total ?? items.length}
    {capped}
    {unknown}
    {busy}
    {kept}
    testid="collections-grid"
  >
    {#snippet item(value)}
      {@render card(value)}
    {/snippet}
  </VirtualList>
{:else}
  <div
    class="grid grid-cols-2 gap-4 px-0 sm:grid-cols-3 lg:grid-cols-5"
    data-testid={loading ? 'collections-loading' : 'collections-grid'}
  >
    {#if loading}
      {#each Array.from({ length: 10 }, (_, i) => i) as i (i)}
        <div class="flex flex-col gap-2">
          <Skeleton block class="aspect-[4/3]" />
          <Skeleton lines={1} class="w-2/3" />
        </div>
      {/each}
    {:else}
      {@render children?.()}
    {/if}
  </div>
{/if}
