<script lang="ts">
  /**
   * The other plates read in the same photo as this vehicle, or in the same video within a
   * window of seconds, the most often together first. The window is the person's to choose; the
   * counts and the days are served.
   */
  import type { TogetherVehicle } from '$contracts/ts/libraryWire';
  import { getVehicleTogether } from '$lib/api_libraryVehicles';
  import { formatDay } from '$lib/format/date';
  import { pluralTotal } from '$lib/format/count';
  import { TOGETHER_WINDOWS } from '$lib/library/vehiclesView';
  import RelatedVehicleList from './RelatedVehicleList.svelte';

  interface Props {
    vehicleId: string;
  }
  let { vehicleId }: Props = $props();

  let windowS = $state<number>(TOGETHER_WINDOWS[1]!.value);

  const detail = (v: TogetherVehicle): string => {
    const times = pluralTotal(v.together_count, false, 'time');
    return v.last_together ? `${times} · last ${formatDay(v.last_together)}` : times;
  };
</script>

<RelatedVehicleList
  testid="vehicle-together"
  noun="vehicles seen together"
  emptyTitle="No other plate was read with this one"
  emptyDescription="Plates in the same photo, or in the same video close in time, appear here."
  reloadKey={`${vehicleId}|${windowS}`}
  fetchPage={async (cursor) => {
    const page = await getVehicleTogether(vehicleId, { cursor, window_s: windowS });
    return { rows: page.vehicles, next_cursor: page.next_cursor };
  }}
  {detail}
>
  {#snippet controls()}
    <label class="block text-body">
      <span class="mb-1 block text-meta text-fg-2">In a video, within</span>
      <select
        class="select touch:min-h-11"
        bind:value={windowS}
        data-testid="vehicle-together-window"
      >
        {#each TOGETHER_WINDOWS as w (w.value)}
          <option value={w.value}>{w.label}</option>
        {/each}
      </select>
    </label>
  {/snippet}
</RelatedVehicleList>
