<script lang="ts">
  /**
   * One photo of the grid at its laid-out box: a button named by the served alt text that shows
   * the served 360 px thumbnail.
   */
  import type { PhotoTile as Tile } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';
  import type { Box } from '$lib/library/timelineLayout';

  interface Props {
    photo: Tile;
    box: Box;
    onopen: (photo: Tile) => void;
  }
  let { photo, box, onopen }: Props = $props();
</script>

<button
  type="button"
  class="group absolute overflow-hidden rounded-chip bg-surface-2 focus-visible:z-10"
  style:top="{box.top}px"
  style:left="{box.left}px"
  style:width="{box.width}px"
  style:height="{box.height}px"
  aria-label={photo.alt}
  data-testid="photo-tile"
  data-image-id={photo.image_id}
  onclick={() => onopen(photo)}
>
  <img
    src={resolveApiUrl(photo.thumbnail_url)}
    alt=""
    loading="lazy"
    decoding="async"
    draggable="false"
    class="size-full object-cover"
  />
</button>
