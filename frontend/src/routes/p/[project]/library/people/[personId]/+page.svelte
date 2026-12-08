<script lang="ts">
  import { page } from '$app/state';
  import PersonScreen from '$lib/components/library/people/PersonScreen.svelte';
</script>

{#key page.params.personId}
  <PersonScreen personId={page.params.personId!} />
{/key}
