<script lang="ts">
  /**
   * The Backup screen for who may see it. The backup routes answer an administrator only, so a member
   * who reaches the address is told that, in a sentence, and no backup call is made; the sidebar and the
   * palette leave the entry out for a member.
   */
  import BackupPage from '$components/backup/BackupPage.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';

  /** The served role is `admin`. */
  let { admin }: { admin: boolean } = $props();
</script>

{#if admin}
  <BackupPage />
{:else}
  <PageShell width="full" data-testid="backup-admin-only">
    <PageHeader title="Backup" />
    <EmptyState
      icon="lock"
      title="Only an administrator can manage backups"
      description="Ask an administrator of this server to back up the library or to restore it."
    />
  </PageShell>
{/if}
