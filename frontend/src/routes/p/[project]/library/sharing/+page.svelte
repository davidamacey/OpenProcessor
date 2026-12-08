<script lang="ts">
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import LinksPage from '$lib/components/sharing/owner/LinksPage.svelte';
  import PartnersPage from '$lib/components/sharing/owner/PartnersPage.svelte';
</script>

<PageShell>
  <PageHeader
    title="Links and partners"
    description="Who can see your library without signing in, and who sees all of it."
  />
  <LinksPage />
  <PartnersPage />
</PageShell>
