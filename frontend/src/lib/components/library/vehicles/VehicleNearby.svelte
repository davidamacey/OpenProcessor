<script lang="ts">
  /**
   * The other plates read near the places this vehicle was seen at: within a radius of its latest
   * places, the plate seen at the most of those places first. The radius is the person's to
   * choose; the counts and the distance are served.
   */
  import type { NearbyVehicle } from '$contracts/ts/libraryWire';
  import { getVehicleNearby } from '$lib/api_libraryVehicles';
  import { pluralTotal } from '$lib/format/count';
  import { NEARBY_RADII } from '$lib/library/vehiclesView';
  import RelatedVehicleList from './RelatedVehicleList.svelte';

  interface Props {
    vehicleId: string;
  }
  let { vehicleId }: Props = $props();

  let radiusM = $state<number>(NEARBY_RADII[1]!.value);

  const detail = (v: NearbyVehicle): string =>
    `${pluralTotal(v.shared_places, false, 'place')} · as close as ${v.nearest_m.toLocaleString()} m`;
</script>

<RelatedVehicleList
  testid="vehicle-nearby"
  noun="vehicles seen nearby"
  emptyTitle="No other plate was read near these places"
  emptyDescription="Plates read close to where this vehicle was seen appear here."
  reloadKey={`${vehicleId}|${radiusM}`}
  fetchPage={async (cursor) => {
    const page = await getVehicleNearby(vehicleId, { cursor, radius_m: radiusM });
    return { rows: page.vehicles, next_cursor: page.next_cursor };
  }}
  {detail}
>
  {#snippet controls()}
    <label class="block text-body">
      <span class="mb-1 block text-meta text-fg-2">Within</span>
      <select
        class="select touch:min-h-11"
        bind:value={radiusM}
        data-testid="vehicle-nearby-radius"
      >
        {#each NEARBY_RADII as r (r.value)}
          <option value={r.value}>{r.label}</option>
        {/each}
      </select>
    </label>
  {/snippet}
</RelatedVehicleList>
