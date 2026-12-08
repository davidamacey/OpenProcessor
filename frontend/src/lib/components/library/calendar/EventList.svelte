<script lang="ts">
  /**
   * Events and trips: the kind switch (kept in the address), the grid of cards in the server's
   * order paged by cursor, and Update events (the new photos) and Search all photos again, which queue a job and follow
   * it. The total, the order and what each card says are the server's.
   */
  import { untrack } from 'svelte';
  import { SvelteURLSearchParams } from 'svelte/reactivity';
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import { page } from '$app/state';
  import Button from '$components/ui/Button.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Segmented from '$components/ui/Segmented.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import TileSizeBar from '$components/ui/TileSizeBar.svelte';
  import VirtualList from '$components/ui/VirtualList.svelte';
  import { tileSizeStore } from '$lib/library/tileSize.svelte';
  import type { EventCard as EventCardWire } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { getEvents, rebuildEvents } from '$lib/api_libraryCalendar';
  import { pluralTotal } from '$lib/format/count';
  import { followJob } from '$lib/jobs/followJob';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { listKey } from '$lib/listCache';
  import { createPager } from '$lib/pager.svelte';
  import { gridPack } from '$lib/virtual/pack';
  import { toastStore } from '$stores/toast.svelte';
  import { EVENT_KIND_FILTERS } from './calendarLabels';
  import EventCard from './EventCard.svelte';

  // The kind is the address's `?kind=`; a value the table does not know shows everything. `?every=1`
  // lists the routine days too: by default only the events that stand out are listed.
  const kind = $derived.by(() => {
    const k = page.url.searchParams.get('kind');
    return k && k in EVENT_KIND_FILTERS ? k : null;
  });

  const every = $derived(page.url.searchParams.get('every') === '1');

  let rebuilding = $state<'incremental' | 'full' | null>(null);

  const pager = createPager<EventCardWire>({
    fetchPage: async (cursor) => {
      const got = await getEvents({ kind, notable: !every, cursor });
      return {
        items: got.events,
        total: got.total,
        total_capped: got.total_capped,
        total_unknown: got.total_unknown,
        next_cursor: got.next_cursor,
      };
    },
    keyOf: (e) => e.event_id,
    cacheKey: () => listKey('/library/events', { kind, every }),
  });
  /** Cards at least this wide, as many to a row as the pane holds. */
  const EVENT_PACK = $derived(
    gridPack<EventCardWire>({ min: tileSizeStore.px('collections', 200), gap: 16 }),
  );

  $effect(() => {
    void kind;
    void every;
    untrack(() => void pager.loadFirst({ restore: true }));
  });

  function show(nextKind: string, nextEvery: boolean): void {
    const params = new SvelteURLSearchParams();
    if (nextKind !== '') params.set('kind', nextKind);
    if (nextEvery) params.set('every', '1');
    const query = params.size > 0 ? `?${params}` : '';
    void goto(resolve(`${libraryHref('/library/events')}${query}` as '/'), {
      replace: true,
      reset: false,
    });
  }

  const choose = (next: string): void => show(next, every);

  async function rebuild(scope: 'incremental' | 'full'): Promise<void> {
    rebuilding = scope;
    try {
      const ref = await rebuildEvents(scope);
      toastStore.info('Looking for events. You can keep using the library.');
      const done = await followJob(ref.id);
      if (done.status === 'completed' || done.status === 'completed_with_errors') {
        toastStore.success('Events are up to date');
        void pager.loadFirst();
      } else {
        toastStore.error(done.error_message ?? 'The events could not be updated');
      }
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      rebuilding = null;
    }
  }

  const status = $derived(
    pager.error !== null && pager.items.length === 0
      ? 'failed'
      : pager.loaded
        ? 'ready'
        : 'loading',
  );
  const empty = $derived(status === 'ready' && pager.items.length === 0);
  const kindLabel = $derived(
    kind ? EVENT_KIND_FILTERS[kind]!.toLowerCase() : 'events and trips',
  );
</script>

<PageShell width="full" data-testid="events-page">
  <PageHeader
    title="Events and trips"
    description={status === 'ready' && !empty
      ? `${pluralTotal(pager.total, pager.totalCapped, 'event')} found in your photos`
      : 'Days and journeys found in your photos by when and where they were taken.'}
    describing={status === 'loading'}
  >
    {#snippet actions()}
      <div
        class="flex w-full flex-col gap-2 sm:w-auto sm:flex-row sm:flex-wrap sm:items-center"
      >
        <Segmented
          label="Show"
          size="sm"
          value={kind ?? ''}
          onchange={choose}
          options={[
            { value: '', label: 'All' },
            ...Object.entries(EVENT_KIND_FILTERS).map(([value, label]) => ({
              value,
              label,
            })),
          ]}
        />
        <Segmented
          label="Days"
          size="sm"
          value={every ? 'every' : 'notable'}
          onchange={(next) => show(kind ?? '', next === 'every')}
          options={[
            { value: 'notable', label: 'Notable', title: 'Outings, trips and busy days' },
            {
              value: 'every',
              label: 'Every day',
              title: 'Every day found, the routine ones too',
            },
          ]}
        />
        {#if !(empty && !kind)}
          <div class="flex flex-wrap gap-2 max-sm:[&>button]:grow">
            <Button
              icon="list-restart"
              class="touch:min-h-11"
              loading={rebuilding === 'full'}
              disabled={rebuilding !== null}
              title="Look at every photo again, not only the new ones. This takes longer."
              data-testid="rebuild-events"
              onclick={() => void rebuild('full')}
            >
              Search all photos again
            </Button>
            <Button
              variant={empty && !kind ? 'secondary' : 'primary'}
              icon="refresh-cw"
              class="touch:min-h-11"
              loading={rebuilding === 'incremental'}
              disabled={rebuilding !== null}
              title="Look for events in the photos added since the last time"
              data-testid="update-events"
              onclick={() => void rebuild('incremental')}
            >
              Update events
            </Button>
          </div>
        {/if}
      </div>
    {/snippet}
  </PageHeader>

  {#if status === 'loading'}
    <div
      class="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-4"
      data-testid="events-loading"
    >
      {#each Array.from({ length: 8 }, (_, i) => i) as i (i)}
        <div class="flex flex-col gap-2">
          <Skeleton block class="aspect-[4/3]" />
          <Skeleton lines={2} class="w-2/3" />
        </div>
      {/each}
    </div>
  {:else if status === 'failed'}
    <ErrorState
      title="Your events did not load"
      message={pager.error ?? undefined}
      onretry={() => void pager.loadFirst()}
    />
  {:else if empty}
    <EmptyState
      icon={kind === 'trip' ? 'trip' : 'events'}
      title={`No ${kindLabel} yet`}
      description={kind
        ? 'Nothing of this kind has been found. Show every kind to see what there is.'
        : 'Events are found in photos that have a date. Update events after adding photos.'}
    >
      {#snippet action()}
        {#if kind}
          <Button onclick={() => choose('')}>Show all events and trips</Button>
        {:else}
          <Button
            variant="primary"
            icon="refresh-cw"
            loading={rebuilding === 'incremental'}
            onclick={() => void rebuild('incremental')}
          >
            Update events
          </Button>
        {/if}
      {/snippet}
    </EmptyState>
  {:else}
    <TileSizeBar family="collections" />
    <VirtualList
      items={pager.items}
      itemKey={(e) => e.event_id}
      pack={EVENT_PACK}
      columnGap={16}
      rowGap={16}
      label="Events and trips"
      total={pager.total}
      capped={pager.totalCapped}
      unknown={pager.totalUnknown}
      busy={pager.loadingMore}
      kept={pager}
      testid="events-grid"
    >
      {#snippet item(e)}
        <EventCard event={e} />
      {/snippet}
    </VirtualList>
    {#if pager.hasMore}
      <InfiniteFooter
        shown={pager.items.length}
        total={pager.total}
        capped={pager.totalCapped}
        unknown={pager.totalUnknown}
        noun="events"
        loading={pager.loadingMore}
        error={pager.error}
        testid="events-more"
        onmore={() => pager.loadMore()}
      />
    {/if}
  {/if}
</PageShell>
