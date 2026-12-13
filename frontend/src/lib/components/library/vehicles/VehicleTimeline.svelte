<script lang="ts">
  /**
   * The times one plate was read, in photos and in videos, newest or oldest first, paged by the
   * served cursor in a virtual list. A row opens the photo in the viewer with the plate boxes
   * shown, a video at the second the vehicle came into view. A plate read very often is refused
   * until the range is narrowed: the server's sentence is shown beside the From and To days, and
   * narrowing them reads the list again. Time and place are served; nothing here reads a plate.
   */
  import { untrack } from 'svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import Segmented from '$components/ui/Segmented.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import VirtualList from '$components/ui/VirtualList.svelte';
  import { structuredDetail } from '$lib/api_errors';
  import type { VehicleSighting } from '$contracts/ts/libraryWire';
  import { getVehicleSightings, type SightingOrder } from '$lib/api_libraryVehicles';
  import { createPager } from '$lib/pager.svelte';
  import {
    SIGHTING_ORDERS,
    dayEnd,
    dayStart,
    sightingHref,
  } from '$lib/library/vehiclesView';
  import VehicleSightingRow from './VehicleSightingRow.svelte';

  interface Props {
    vehicleId: string;
    /** The plate text: the viewer's list is narrowed by it, so its arrows stay among this plate. */
    plate: string;
    /** The served number of sightings; null until the vehicle is read. */
    count: number | null;
  }
  let { vehicleId, plate, count }: Props = $props();

  let order = $state<SightingOrder>('newest');
  let fromDay = $state('');
  let toDay = $state('');
  /** The server's sentence when it refused the list (too many sightings: narrow the days). */
  let refusal = $state<string | null>(null);
  const narrowed = $derived(fromDay !== '' || toDay !== '');

  const sightings = createPager<VehicleSighting>({
    fetchPage: async (cursor) => {
      try {
        const res = await getVehicleSightings(vehicleId, {
          cursor,
          order,
          from: dayStart(fromDay),
          to: dayEnd(toDay),
        });
        return { items: res.sightings, next_cursor: res.next_cursor };
      } catch (e) {
        const served = structuredDetail(e);
        if (served && served.error !== 'plate_text_off') refusal = served.message;
        throw e;
      }
    },
    keyOf: (s) => s.sighting_id,
  });

  $effect(() => {
    void vehicleId;
    void order;
    void fromDay;
    void toDay;
    untrack(() => {
      refusal = null;
      void sightings.loadFirst();
    });
  });
</script>

<div class="flex flex-col gap-3" data-testid="vehicle-timeline">
  <div class="flex flex-wrap items-end gap-x-4 gap-y-2">
    <Segmented
      label="Order"
      showLabel
      value={order}
      options={SIGHTING_ORDERS.map((o) => ({ value: o.value, label: o.label }))}
      onchange={(v) => (order = v === 'oldest' ? 'oldest' : 'newest')}
    />
    <label class="block text-body">
      <span class="mb-1 block text-meta text-fg-2">From</span>
      <input
        class="input touch:min-h-11"
        type="date"
        max={toDay || undefined}
        bind:value={fromDay}
        data-testid="vehicle-from"
      />
    </label>
    <label class="block text-body">
      <span class="mb-1 block text-meta text-fg-2">To</span>
      <input
        class="input touch:min-h-11"
        type="date"
        min={fromDay || undefined}
        bind:value={toDay}
        data-testid="vehicle-to"
      />
    </label>
    {#if narrowed}
      <button
        type="button"
        class="btn touch:min-h-11"
        onclick={() => {
          fromDay = '';
          toDay = '';
        }}
      >
        Any day
      </button>
    {/if}
  </div>

  {#if sightings.loading}
    <div class="flex flex-col gap-2" data-testid="vehicle-timeline-loading">
      {#each [0, 1, 2, 3] as n (n)}
        <Skeleton block class="h-20" />
      {/each}
    </div>
  {:else if refusal !== null}
    <p
      class="rounded-card border border-line bg-surface-1 p-4 text-body text-fg-1"
      role="status"
      data-testid="vehicle-timeline-refused"
    >
      {refusal}
    </p>
  {:else if sightings.error && sightings.items.length === 0}
    <ErrorState
      title="The sightings did not load"
      message={sightings.error}
      onretry={() => void sightings.loadFirst()}
    />
  {:else if sightings.items.length === 0}
    <EmptyState
      icon="car"
      title="No sightings in these days"
      description="Photos and videos where this plate was read appear here."
    />
  {:else}
    <VirtualList
      items={sightings.items}
      itemKey={(s) => s.sighting_id}
      rowGap={8}
      label="Sightings of this vehicle"
      total={narrowed ? 0 : (count ?? 0)}
      unknown={narrowed || count === null}
      busy={sightings.loadingMore}
      testid="vehicle-sightings"
    >
      {#snippet item(s)}
        <VehicleSightingRow sighting={s} href={sightingHref(s, plate)} />
      {/snippet}
    </VirtualList>
    {#if sightings.hasMore}
      <InfiniteFooter
        shown={sightings.items.length}
        total={narrowed ? 0 : (count ?? 0)}
        capped={false}
        unknown={narrowed || count === null}
        noun="sightings"
        loading={sightings.loadingMore}
        error={sightings.error}
        testid="vehicle-sightings-more"
        onmore={() => sightings.loadMore()}
      />
    {/if}
  {/if}
</div>
