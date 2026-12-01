<script lang="ts">
  import EmptyState from '$components/ui/EmptyState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
</script>

<PageShell width="full" data-testid="prints-page">
  <PageHeader
    title="Prints and books"
    description="Photo books, printed calendars, prints, collages and contact sheets made from your photos."
  />
  <EmptyState
    icon="prints"
    title="Nothing made yet"
    description="Books and printed calendars you start will be listed here."
  />
</PageShell>
