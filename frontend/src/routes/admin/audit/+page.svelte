<script lang="ts">
  /** The server's audit log: who did what, when and from where. */
  import AuditTable from '$components/admin/AuditTable.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
</script>

<div>
  <PageHeader
    title="Audit log"
    description="Sign-ins, refusals and changes to people, newest first."
  />
  <AuditTable />
</div>
