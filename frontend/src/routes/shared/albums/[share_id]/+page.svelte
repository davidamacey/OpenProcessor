<script lang="ts">
  import { page } from '$app/state';
  import SharedAlbumPage from '$lib/components/sharing/recipient/SharedAlbumPage.svelte';

  const shareId = $derived(page.params.share_id ?? '');
</script>

{#key shareId}
  <SharedAlbumPage {shareId} />
{/key}
