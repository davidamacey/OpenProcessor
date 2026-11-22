<script lang="ts">
  /**
   * One place: its cover photo, its name and how many photos it holds. The whole card is one
   * link that opens the place (the places inside it, or at the deepest level its photos); the
   * way to every photo of a place that has places inside is on its own page. Name, count and
   * cover are the server's.
   */
  import { resolve } from '$app/paths';
  import Icon from '$components/ui/Icon.svelte';
  import type { PlaceEntry } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';
  import { plural } from '$lib/format/plural';

  interface Props {
    place: PlaceEntry;
    /** Where the card goes: the places inside, or the photos at the deepest level. */
    openHref: string;
    /** The card opens more places rather than photos. */
    drills: boolean;
  }
  let { place, openHref, drills }: Props = $props();
  const count = $derived(plural(place.photo_count, 'photo'));
</script>

<a
  href={resolve(openHref as '/')}
  class="group flex flex-col gap-2 rounded-card focus-visible:outline-2"
  aria-label="{drills ? 'Open' : 'Show photos in'} {place.name}, {count}"
  title="{drills ? 'Open' : 'Show photos in'} {place.name}"
  data-testid="place-card"
  data-place={place.key}
>
  <span
    class="relative flex aspect-[4/3] items-center justify-center overflow-hidden rounded-card bg-surface-2"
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
  </span>
  <span class="min-w-0 px-0.5">
    <span class="block truncate text-body font-medium text-fg-1" title={place.name}>
      {place.name}
    </span>
    <span class="block text-meta text-fg-2 tabular-nums">{count}</span>
  </span>
</a>
