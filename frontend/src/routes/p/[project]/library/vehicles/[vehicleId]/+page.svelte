<script lang="ts">
  import { page } from '$app/state';
  import VehicleScreen from '$components/library/vehicles/VehicleScreen.svelte';
</script>

{#key page.params.vehicleId}
  <VehicleScreen vehicleId={page.params.vehicleId ?? ''} />
{/key}
