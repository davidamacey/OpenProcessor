<script lang="ts">
  import { page } from '$app/state';
  import AlbumPage from '$components/library/collections/AlbumPage.svelte';
</script>

{#key page.params.albumId}
  <AlbumPage albumId={page.params.albumId!} />
{/key}
