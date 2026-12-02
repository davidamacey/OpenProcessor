<script lang="ts">
  /** The phones of the library, one row each, in the order the server served them. */
  import type { PhoneDevice } from '$contracts/ts/libraryWire';
  import PhoneRow from './PhoneRow.svelte';

  interface Props {
    devices: PhoneDevice[];
    onforget: (device: PhoneDevice) => void;
  }
  let { devices, onforget }: Props = $props();
</script>

<ul class="flex flex-col gap-3" aria-label="Phones" data-testid="phone-list">
  {#each devices as device (device.device_id)}
    <PhoneRow {device} {onforget} />
  {/each}
</ul>
