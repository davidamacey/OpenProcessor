<script lang="ts">
  import { page } from '$app/state';
  import ThingPhotos from '$components/library/things/ThingPhotos.svelte';
</script>

<ThingPhotos
  thingId={page.params.thingId ?? ''}
  label={page.url.searchParams.get('label')}
/>
