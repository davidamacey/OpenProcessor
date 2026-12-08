<script lang="ts">
  /**
   * The places of one level as cover cards: countries first, and a card opens the places inside
   * it, down to a town, whose card opens its photos (the search screen narrowed to the place);
   * a place with places inside offers all its photos beside its name in the breadcrumb. A switch
   * above the cards shows the landmarks inside the place instead: a landmark's card opens its
   * photos. The landmark names and keys are the server's.
   * The steps taken are a breadcrumb above the cards and live in the address. Pages of places
   * load by themselves as the foot of the list comes near (`InfiniteFooter`).
   */
  import { untrack } from 'svelte';
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import LibraryHomeLink from '$components/library/LibraryHomeLink.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import PlaceCard from '$components/library/places/PlaceCard.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import Segmented from '$components/ui/Segmented.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import VirtualList from '$components/ui/VirtualList.svelte';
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
  import { listKey } from '$lib/listCache';
  import { createPager } from '$lib/pager.svelte';
  import { gridPack } from '$lib/virtual/pack';

  interface Props {
    trail: readonly TrailStep[];
    /** The landmarks inside the last step are listed instead of the next level. */
    landmarks?: boolean;
    /** Tells the page how to word its title line. */
    onloaded?: (summary: string) => void;
  }
  let { trail, landmarks = false, onloaded }: Props = $props();

  const LEVEL_NOUNS: Record<PlaceLevel, [string, string]> = {
    country: ['country', 'countries'],
    admin1: ['region', 'regions'],
    locality: ['town', 'towns'],
    point: ['landmark', 'landmarks'],
  };

  const query = $derived(placesQueryOf(trail, landmarks));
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
    cacheKey: () =>
      listKey('/library/places', { level: query.level, parent: query.parent ?? null }),
  });
  /** Cards at least this wide, as many to a row as the pane holds. */
  const PLACE_PACK = gridPack<PlaceEntry>({ min: 190, gap: 16 });

  $effect(() => {
    void query;
    untrack(() => void pager.loadFirst({ restore: true }));
  });

  $effect(() => {
    if (!pager.loaded || pager.total === 0) return;
    const [one, many] = LEVEL_NOUNS[query.level];
    onloaded?.(
      `${pager.totalText} ${pager.total === 1 && !pager.totalCapped ? one : many}`,
    );
  });

  const here = (steps: readonly TrailStep[], withLandmarks = landmarks): string => {
    const search = trailSearch(steps, withLandmarks);
    return libraryHref(`/library/places`) + (search ? `?${search}` : '');
  };
  const photosOf = (place: Pick<PlaceEntry, 'key'>): string =>
    searchHref({ q: '', filter: { ...NO_FILTER, place: [place.key] } });
  const openOf = (place: PlaceEntry): string => {
    const next = drillInto(trail, place, landmarks);
    return next ? here(next) : photosOf(place);
  };

  const LISTS = [
    { value: 'areas', label: 'By area' },
    { value: 'landmarks', label: 'Landmarks' },
  ];
  const showList = (next: string): void =>
    void goto(resolve(here(trail, next === 'landmarks') as '/'));
</script>

<div class="mb-3">
  <Segmented
    label="List"
    options={LISTS}
    value={landmarks ? 'landmarks' : 'areas'}
    onchange={showList}
  />
</div>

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
{:else if pager.error && pager.items.length === 0}
  <ErrorState
    title="Your places did not load"
    message={pager.error}
    onretry={() => void pager.loadFirst()}
  />
{:else if pager.items.length === 0 && landmarks}
  <EmptyState
    icon="location"
    title="No landmarks here"
    description="Photos taken near a landmark appear here once the places of interest are installed in Settings."
  >
    {#snippet action()}
      <a
        class="btn btn-primary"
        href={resolve(here(trail, false) as '/')}
        data-testid="places-show-areas"
      >
        Show places by area
      </a>
    {/snippet}
  </EmptyState>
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
  <VirtualList
    items={pager.items}
    itemKey={(p) => p.key}
    pack={PLACE_PACK}
    columnGap={16}
    rowGap={16}
    label="Places"
    total={pager.total}
    capped={pager.totalCapped}
    unknown={pager.totalUnknown}
    busy={pager.loadingMore}
    kept={pager}
    testid="places-grid"
  >
    {#snippet item(place)}
      <PlaceCard
        {place}
        openHref={openOf(place)}
        drills={drillInto(trail, place, landmarks) !== null}
      />
    {/snippet}
  </VirtualList>
  {#if pager.hasMore}
    <InfiniteFooter
      shown={pager.items.length}
      total={pager.total}
      capped={pager.totalCapped}
      unknown={pager.totalUnknown}
      noun="places"
      loading={pager.loadingMore}
      error={pager.error}
      testid="places-more"
      onmore={() => pager.loadMore()}
    />
  {/if}
{/if}
