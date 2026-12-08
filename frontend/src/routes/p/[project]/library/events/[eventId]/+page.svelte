<script lang="ts">
  import { page } from '$app/state';
  import EventDetail from '$components/library/calendar/EventDetail.svelte';
</script>

{#key page.params.eventId}
  <EventDetail eventId={page.params.eventId!} />
{/key}
