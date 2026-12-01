<script lang="ts">
  import EmptyState from '$components/ui/EmptyState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
</script>

<PageShell width="full" data-testid="print-editor-page">
  <PageHeader title="Edit pages" />
  <EmptyState
    icon="book"
    title="This document is not open yet"
    description="Its pages will appear here."
  />
</PageShell>
