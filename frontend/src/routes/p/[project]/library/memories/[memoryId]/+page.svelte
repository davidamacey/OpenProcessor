<script lang="ts">
  import { page } from '$app/state';
  import MemoryPage from '$components/library/memories/MemoryPage.svelte';
</script>

{#key page.params.memoryId}
  <MemoryPage memoryId={page.params.memoryId ?? ''} />
{/key}
