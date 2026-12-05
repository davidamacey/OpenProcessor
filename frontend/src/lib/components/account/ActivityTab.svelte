<script lang="ts">
  /** The person's own recent security activity: sign-ins, changes and refusals, newest first. */
  import { onMount } from 'svelte';
  import AuditRows from '$components/account/AuditRows.svelte';
  import Section from '$components/ui/Section.svelte';
  import { listActivity, type AuditEventView, type AuditPage } from '$lib/api_account';
  import PagedFrame from './PagedFrame.svelte';
  import { PagedList } from './pagedList.svelte';

  const list = new PagedList<AuditEventView, AuditPage>(
    listActivity,
    (page) => page.events,
  );
  onMount(() => {
    void list.load();
    return () => list.dispose();
  });
</script>

<Section title="Activity" description="Recent sign-ins and changes to your account.">
  <PagedFrame
    {list}
    noun="events"
    emptyTitle="No activity yet"
    emptyDescription="Sign-ins and changes to your account will be listed here."
  >
    <AuditRows rows={list.items} label="Activity" testIdPrefix="activity" />
  </PagedFrame>
</Section>
