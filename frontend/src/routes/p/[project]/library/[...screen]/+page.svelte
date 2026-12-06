<script lang="ts">
  /**
   * A library address that is no screen: every sidebar entry and the photo viewer have routes of
   * their own, so only a mistyped or stale address reaches this one.
   */
  import LibraryHomeLink from '$components/library/LibraryHomeLink.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
</script>

<PageShell width="full">
  <PageHeader title="Page not found" />
  <EmptyState
    icon="circle-help"
    title="There is no library page here"
    description="Check the address, or go back to your photos."
  >
    {#snippet action()}
      <LibraryHomeLink />
    {/snippet}
  </EmptyState>
</PageShell>
