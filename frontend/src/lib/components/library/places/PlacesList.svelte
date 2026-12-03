<script lang="ts">
  /**
   * The places of one level as cover cards: countries first, and a card opens the places inside
   * it, down to a town, whose card opens its photos (the search screen narrowed to the place);
   * a place with places inside offers all its photos beside its name in the breadcrumb.
   * The steps taken are a breadcrumb above the cards and live in the address. Pages of places
   * load behind a "Show more places" button.
   */
  import { untrack } from 'svelte';
  import { resolve } from '$app/paths';
  import LibraryHomeLink from '$components/library/LibraryHomeLink.svelte';
  import PlaceCard from '$components/library/places/PlaceCard.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Button from '$components/ui/Button.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { PlaceEntry } from '$contracts/ts/libraryWire';
  import { getPlaces } from '$lib/api_libraryPlaces';
  import { libraryHref } from '$lib/library/libraryUrl';
  import {
    drillInto,
    placesQueryOf,
    trailSearch,
    type PlaceLevel,
    type TrailStep,
  } from '$lib/library/placesTrail';
  import { searchHref } from '$lib/library/searchUrl';
  import { NO_FILTER } from '$lib/library/timelineStore.svelte';
  import { createPager } from '$lib/pager.svelte';

  interface Props {
    trail: readonly TrailStep[];
    /** Tells the page how to word its title line. */
    onloaded?: (summary: string) => void;
  }
  let { trail, onloaded }: Props = $props();

  const LEVEL_NOUNS: Record<PlaceLevel, [string, string]> = {
    country: ['country', 'countries'],
    admin1: ['region', 'regions'],
    locality: ['town', 'towns'],
  };

  const query = $derived(placesQueryOf(trail));
  const pager = createPager<PlaceEntry>({
    fetchPage: async (cursor) => {
      const { level, parent } = query;
      const res = await getPlaces({ level, parent, cursor });
      return {
        items: res.places,
        total: res.total,
        total_capped: res.total_capped,
        total_unknown: res.total_unknown,
        next_cursor: res.next_cursor,
      };
    },
    keyOf: (p) => p.key,
  });

  $effect(() => {
    void query;
    untrack(() => void pager.loadFirst());
  });

  $effect(() => {
    if (!pager.loaded || pager.total === 0) return;
    const [one, many] = LEVEL_NOUNS[query.level];
    onloaded?.(
      `${pager.totalText} ${pager.total === 1 && !pager.totalCapped ? one : many}`,
    );
  });

  const here = (steps: readonly TrailStep[]): string => {
    const search = trailSearch(steps);
    return libraryHref(`/library/places`) + (search ? `?${search}` : '');
  };
  const photosOf = (place: Pick<PlaceEntry, 'key'>): string =>
    searchHref({ q: '', filter: { ...NO_FILTER, place: [place.key] } });
  const openOf = (place: PlaceEntry): string => {
    const next = drillInto(trail, place);
    return next ? here(next) : photosOf(place);
  };
</script>

{#if trail.length > 0}
  <nav aria-label="Where you are in Places" class="mb-3" data-testid="places-trail">
    <ol class="flex flex-wrap items-center gap-1 text-body text-fg-2">
      <li>
        <a class="btn-sm btn-ghost" href={resolve(here([]) as '/')}>All places</a>
      </li>
      {#each trail as step, i (step.key)}
        <li class="flex items-center gap-1">
          <Icon name="chevron-right" size={14} class="text-fg-3" />
          {#if i === trail.length - 1}
            <span class="font-medium text-fg-1" aria-current="page">{step.name}</span>
            <a
              class="btn-sm btn-ghost ml-2"
              href={resolve(photosOf(step) as '/')}
              data-testid="place-trail-photos"
            >
              Show photos in {step.name}
            </a>
          {:else}
            <a
              class="btn-sm btn-ghost"
              href={resolve(here(trail.slice(0, i + 1)) as '/')}
            >
              {step.name}
            </a>
          {/if}
        </li>
      {/each}
    </ol>
  </nav>
{/if}

{#if pager.loading}
  <div
    class="grid grid-cols-2 gap-4 md:grid-cols-4 xl:grid-cols-5"
    data-testid="places-loading"
  >
    {#each Array.from({ length: 10 }, (_, i) => i) as i (i)}
      <Skeleton block class="aspect-[4/3]" />
    {/each}
  </div>
{:else if pager.error}
  <ErrorState
    title="Your places did not load"
    message={pager.error}
    onretry={() => void pager.loadFirst()}
  />
{:else if pager.items.length === 0}
  <EmptyState
    icon="location"
    title={trail.length > 0 ? 'No places inside this place' : 'No places yet'}
    description={trail.length > 0
      ? 'Go back to see the other places.'
      : 'Photos with a location appear here by country, region and town.'}
  >
    {#snippet action()}
      {#if trail.length > 0}
        <a class="btn btn-primary" href={resolve(here([]) as '/')}>Show all places</a>
      {:else}
        <LibraryHomeLink />
      {/if}
    {/snippet}
  </EmptyState>
{:else}
  <ul
    class="grid grid-cols-2 gap-4 md:grid-cols-4 xl:grid-cols-5"
    data-testid="places-grid"
  >
    {#each pager.items as place (place.key)}
      <li>
        <PlaceCard
          {place}
          openHref={openOf(place)}
          drills={drillInto(trail, place) !== null}
        />
      </li>
    {/each}
  </ul>
  {#if pager.hasMore}
    <div class="flex justify-center py-4">
      <Button
        loading={pager.loadingMore}
        data-testid="places-more"
        onclick={() => void pager.loadMore()}
      >
        Show more places
      </Button>
    </div>
  {/if}
{/if}
