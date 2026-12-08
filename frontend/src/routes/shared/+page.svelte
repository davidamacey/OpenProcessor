<script lang="ts">
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import SharedWithMe from '$lib/components/sharing/recipient/SharedWithMe.svelte';
  import { backTo } from '$lib/projectPaths';
</script>

<PageShell>
  <PageHeader
    title="Shared with me"
    description="Albums and libraries other people share with you."
    back={backTo('/')}
  />
  <SharedWithMe />
</PageShell>
