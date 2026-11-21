<script lang="ts">
  /**
   * One place: its cover photo, its name and how many photos it holds. The picture opens the
   * place (the places inside it, or at the deepest level its photos); "Show photos" beside the
   * name always goes to the photos. Name, count and cover are the server's.
   */
  import { resolve } from '$app/paths';
  import Icon from '$components/ui/Icon.svelte';
  import type { PlaceEntry } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';
  import { plural } from '$lib/format/plural';

  interface Props {
    place: PlaceEntry;
    /** Where the picture goes: the places inside, or the photos at the deepest level. */
    openHref: string;
    /** The photos taken here. */
    photosHref: string;
    /** The picture opens more places, so a separate way to the photos is offered. */
    drills: boolean;
  }
  let { place, openHref, photosHref, drills }: Props = $props();
  const count = $derived(plural(place.photo_count, 'photo'));
</script>

<article class="flex flex-col gap-2" data-testid="place-card" data-place={place.key}>
  <a
    href={resolve(openHref as '/')}
    class="relative flex aspect-[4/3] items-center justify-center overflow-hidden rounded-card bg-surface-2 focus-visible:outline-2"
    aria-label="{drills ? 'Open' : 'Show photos in'} {place.name}, {count}"
    title="{drills ? 'Open' : 'Show photos in'} {place.name}"
    data-testid="place-open"
  >
    {#if place.cover_url}
      <img
        src={resolveApiUrl(place.cover_url)}
        alt=""
        loading="lazy"
        decoding="async"
        draggable="false"
        class="size-full object-cover"
      />
    {:else}
      <Icon name="location" size={28} class="text-fg-3" />
    {/if}
  </a>
  <div class="flex items-start justify-between gap-2 px-0.5">
    <div class="min-w-0">
      <p class="truncate text-body font-medium text-fg-1" title={place.name}>
        {place.name}
      </p>
      <p class="text-meta text-fg-2 tabular-nums">{count}</p>
    </div>
    {#if drills}
      <a
        class="btn-sm btn-ghost shrink-0 max-md:min-h-11"
        href={resolve(photosHref as '/')}
        data-testid="place-photos">Show photos</a
      >
    {/if}
  </div>
</article>
