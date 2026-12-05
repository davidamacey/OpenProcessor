<script lang="ts">
  /** The gallery grid: the cards in the order given, with the next page loaded on scroll. */
  import { infiniteScroll } from '$lib/actions/infiniteScroll';
  import { tileSizeStore } from '$lib/library/tileSize.svelte';
  import type { ImageCardWire } from '$lib/types_images';
  import ImageCard from './ImageCard.svelte';

  /** The narrowest a card may be at the middle rung; the tile-size slider (`workspace`) scales it. */
  const CARD_WIDTH = 180;
  const column = $derived(tileSizeStore.px('workspace', CARD_WIDTH));

  interface Props {
    cards: ImageCardWire[];
    isSelected: (imageId: string) => boolean;
    focusedId?: string | null;
    hasMore: boolean;
    loadingMore: boolean;
    onselect: (imageId: string, e: MouseEvent) => void;
    onopen: (imageId: string) => void;
    onlightbox?: (card: ImageCardWire) => void;
    onloadmore: () => void;
  }

  let {
    cards,
    isSelected,
    focusedId = null,
    hasMore,
    loadingMore,
    onselect,
    onopen,
    onlightbox,
    onloadmore,
  }: Props = $props();
</script>

<ul
  class="tile-grid gap-3"
  style:--tile-size="{column}px"
  style:grid-auto-rows="1fr"
  data-testid="image-grid"
>
  {#each cards as card (card.image_id)}
    <ImageCard
      {card}
      selected={isSelected(card.image_id)}
      tileWidth={column}
      focused={focusedId === card.image_id}
      onclick={(e) => onselect(card.image_id, e)}
      onopen={() => onopen(card.image_id)}
      onlightbox={onlightbox ? () => onlightbox(card) : undefined}
    />
  {/each}
</ul>
<div
  use:infiniteScroll={{ onload: onloadmore, disabled: !hasMore || loadingMore }}
  class="h-1"
  aria-hidden="true"
></div>
