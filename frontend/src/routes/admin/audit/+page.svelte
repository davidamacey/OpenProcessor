<script lang="ts">
  /** The server's audit log: who did what, when and from where. */
  import AuditTable from '$components/admin/AuditTable.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import { backTo } from '$lib/projectPaths';
</script>

<PageShell width="full">
  <PageHeader
    title="Audit log"
    description="Sign-ins, refusals and changes to people, newest first."
    back={backTo('/')}
  />
  <AuditTable />
</PageShell>
