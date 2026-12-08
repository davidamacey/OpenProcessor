<script lang="ts">
  import { page } from '$app/state';
  import SmartAlbumPage from '$components/library/collections/SmartAlbumPage.svelte';
</script>

{#key page.params.smartAlbumId}
  <SmartAlbumPage smartAlbumId={page.params.smartAlbumId!} />
{/key}
