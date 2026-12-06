<script lang="ts">
  import { page } from '$app/state';
  import VehiclePhotos from '$components/library/vehicles/VehiclePhotos.svelte';
</script>

<VehiclePhotos vehicleId={page.params.vehicleId ?? ''} />
