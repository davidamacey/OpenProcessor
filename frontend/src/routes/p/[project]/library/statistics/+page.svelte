<script lang="ts">
  import { resolve } from '$app/paths';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import { libraryHref } from '$lib/library/libraryUrl';
</script>

<PageShell width="full">
  <PageHeader title="Statistics" />
  <EmptyState
    icon="statistics"
    title="Coming in a later update"
    description="This screen is not built yet. All your photos are in Photos."
  >
    {#snippet action()}
      <a class="btn btn-primary" href={resolve(libraryHref('/library') as '/')}>
        Go to Photos
      </a>
    {/snippet}
  </EmptyState>
</PageShell>
