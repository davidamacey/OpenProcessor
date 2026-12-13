<script lang="ts">
  /**
   * One vehicle, a plate and everything seen of it: the sightings in time order (photos and
   * videos), where it was seen on the map, the other plates it was read with, and the plates
   * read near its places. The plate, the counts and how sure the best reading is come from the
   * server with the vehicle; the tabs are in the address, so Back and a reload keep the tab. The
   * map and the nearby tabs are off while no sighting has a position.
   */
  import { onMount } from 'svelte';
  import { page } from '$app/state';
  import Chip from '$components/ui/Chip.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import Tabs from '$components/ui/Tabs.svelte';
  import type { Vehicle } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { getVehicle } from '$lib/api_libraryVehicles';
  import {
    clearnessWord,
    tabsOf,
    vehicleDetail,
    vehiclePath,
    type VehicleTab,
  } from '$lib/library/vehiclesView';
  import { plateTextWords as words } from '$lib/plateText/wordsStore.svelte';
  import { backTo, projectHref } from '$lib/projectPaths';
  import VehicleMap from './VehicleMap.svelte';
  import VehicleNearby from './VehicleNearby.svelte';
  import VehicleTimeline from './VehicleTimeline.svelte';
  import VehicleTogether from './VehicleTogether.svelte';

  interface Props {
    vehicleId: string;
  }
  let { vehicleId }: Props = $props();

  /** The vehicle as served; null until it is read, or when it could not be. */
  let vehicle = $state.raw<Vehicle | null>(null);
  let status = $state<'loading' | 'failed' | 'ready'>('loading');
  let failure = $state('');

  async function load(signal?: AbortSignal): Promise<void> {
    status = 'loading';
    try {
      const got = await getVehicle(vehicleId, signal);
      if (signal?.aborted) return;
      vehicle = got;
      status = 'ready';
    } catch (e) {
      if (signal?.aborted) return;
      failure = apiErrorText(e);
      status = 'failed';
    }
  }

  onMount(() => void words.ensure());
  $effect(() => {
    void vehicleId;
    const ctrl = new AbortController();
    vehicle = null;
    void load(ctrl.signal);
    return () => ctrl.abort();
  });

  // The tabs are views of one page: Back leaves the vehicle, it does not walk through them.
  const back = backTo('/library/vehicles', { exact: true });
  const base = $derived(vehiclePath(vehicleId));
  const tabs = $derived(tabsOf(vehicle, page.url.searchParams.get('tab')));
  const active = $derived<VehicleTab>(tabs.active);
</script>

<PageShell width="full" data-testid="vehicle-page">
  <PageHeader
    title={vehicle?.text ?? 'Vehicle'}
    description={vehicle ? vehicleDetail(vehicle) : undefined}
    {back}
  >
    {#snippet meta()}
      {#if vehicle}
        {@const word = clearnessWord(vehicle.clearness, words)}
        <span data-testid="vehicle-clearness">
          <Chip title={word.help}>{word.label}</Chip>
        </span>
      {/if}
    {/snippet}
  </PageHeader>

  {#if status === 'loading'}
    <div data-testid="vehicle-loading"><Skeleton block class="h-40" /></div>
  {:else if status === 'failed'}
    <ErrorState
      title="This vehicle did not load"
      message={failure}
      onretry={() => void load()}
    />
  {:else if vehicle}
    <Tabs
      label="What was seen of this vehicle"
      value={active}
      replace
      items={tabs.items.map((t) => ({
        id: t.id,
        label: t.label,
        disabled: t.disabled,
        href: projectHref(t.id === 'sightings' ? base : `${base}?tab=${t.id}`),
      }))}
    />
    {#if active === 'sightings'}
      <VehicleTimeline {vehicleId} plate={vehicle.text} count={vehicle.sighting_count} />
    {:else if active === 'map'}
      <VehicleMap {vehicleId} />
    {:else if active === 'together'}
      <VehicleTogether {vehicleId} />
    {:else}
      <VehicleNearby {vehicleId} />
    {/if}
  {/if}
</PageShell>
