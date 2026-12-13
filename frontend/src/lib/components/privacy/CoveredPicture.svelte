<script lang="ts">
  /**
   * An in-app picture of a photo (a collection's cover, a filmstrip frame, a photo along a track)
   * with the served blur and cover drawn over it. The picture fills its box (`fit` crops or
   * letterboxes it); the layer is placed in the picture's own rectangle from the size of the loaded
   * picture, because a cover carries no aspect of its own. While the picture has not loaded and a
   * box is to be drawn, or while the server says the boxes are not all there, the whole box is
   * covered. A picture with nothing to draw is a plain picture. It draws what is served and
   * decides nothing; the stored bytes are untouched.
   */
  import RedactLayer from '$components/privacy/RedactLayer.svelte';
  import type { RedactBox } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';

  interface Props {
    /** The served picture url (resolved here). */
    src: string;
    alt?: string;
    boxes?: readonly RedactBox[];
    pending?: boolean;
    /** How the box holds the picture: `cover` crops it, `contain` letterboxes it. */
    fit?: 'cover' | 'contain';
    /** Classes of the box that holds the picture (size, rounding, hover). */
    class?: string;
    loading?: 'lazy' | 'eager';
    onerror?: (e: Event) => void;
  }
  let {
    src,
    alt = '',
    boxes = [],
    pending = false,
    fit = 'cover',
    class: className = '',
    loading = 'lazy',
    onerror,
  }: Props = $props();

  let aspect = $state<number>();
  $effect(() => {
    void src;
    aspect = undefined;
  });

  function measured(e: Event): void {
    const img = e.currentTarget as HTMLImageElement;
    if (img.naturalWidth > 0 && img.naturalHeight > 0)
      aspect = img.naturalWidth / img.naturalHeight;
  }
</script>

<span class="relative block overflow-hidden {className}" data-testid="covered-picture">
  <img
    src={resolveApiUrl(src)}
    {alt}
    {loading}
    decoding="async"
    draggable="false"
    class="size-full {fit === 'cover' ? 'object-cover' : 'object-contain'}"
    onload={measured}
    {onerror}
  />
  {#if pending || boxes.length > 0}
    <RedactLayer {boxes} pending={pending || aspect === undefined} {aspect} {fit} />
  {/if}
</span>
