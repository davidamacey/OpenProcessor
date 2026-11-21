<script lang="ts">
  /**
   * One photo of the grid at its laid-out box: a button named by the served alt text. The
   * ThumbHash placeholder shows at once, the served 360 px thumbnail fades in over it. One badge
   * per served `badges` value that has an icon in the registry (a value without one shows
   * nothing), and the heart of a favourite.
   */
  import Icon from '$components/ui/Icon.svelte';
  import { ICONS, type IconName } from '$components/ui/iconRegistry';
  import type { PhotoTile as Tile } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';
  import { placeholderUrl } from '$lib/library/placeholder';
  import type { Box } from '$lib/library/timelineLayout';

  interface Props {
    photo: Tile;
    box: Box;
    onopen: (photo: Tile) => void;
  }
  let { photo, box, onopen }: Props = $props();

  let loaded = $state(false);
  const placeholder = $derived(placeholderUrl(photo.thumbhash));
  const badges = $derived(photo.badges.filter((b): b is IconName => b in ICONS));
</script>

<button
  type="button"
  class="group absolute overflow-hidden rounded-chip bg-surface-2 bg-cover bg-center focus-visible:z-10"
  style:top="{box.top}px"
  style:left="{box.left}px"
  style:width="{box.width}px"
  style:height="{box.height}px"
  style:background-image={placeholder ? `url(${placeholder})` : undefined}
  aria-label={photo.alt}
  title={photo.alt}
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
    class="size-full object-cover transition-opacity duration-200 ease-out {loaded
      ? 'opacity-100'
      : 'opacity-0'}"
    onload={() => (loaded = true)}
  />
  {#if badges.length > 0}
    <span
      class="pointer-events-none absolute top-1 right-1 flex gap-1"
      data-testid="tile-badges"
    >
      {#each badges as badge (badge)}
        <span class="rounded-full bg-black/50 p-1 text-white" data-badge={badge}>
          <Icon name={badge} size={12} />
        </span>
      {/each}
    </span>
  {/if}
  {#if photo.favourite}
    <span class="pointer-events-none absolute bottom-1 left-1 text-white drop-shadow">
      <Icon name="favourite" size={16} class="fill-current" />
    </span>
  {/if}
</button>
