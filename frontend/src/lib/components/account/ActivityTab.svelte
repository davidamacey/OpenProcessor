<script lang="ts">
  /** The person's own recent security activity: sign-ins, changes and refusals, newest first. */
  import { onMount } from 'svelte';
  import Chip from '$components/ui/Chip.svelte';
  import DataTable, { type Column } from '$components/ui/DataTable.svelte';
  import Section from '$components/ui/Section.svelte';
  import { listActivity, type AuditEventView, type AuditPage } from '$lib/api_account';
  import { formatInstant } from '$lib/format/date';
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

  const columns: Column<AuditEventView>[] = [
    { id: 'at', label: 'When' },
    { id: 'what', label: 'What happened' },
    { id: 'outcome', label: 'Result' },
    { id: 'device', label: 'Device' },
    { id: 'ip', label: 'Address' },
  ];
  const TONE: Record<string, 'success' | 'warn' | 'danger'> = {
    ok: 'success',
    refused: 'warn',
    failed: 'danger',
  };
</script>

<Section title="Activity" description="Recent sign-ins and changes to your account.">
  <PagedFrame
    {list}
    emptyTitle="No activity yet"
    emptyDescription="Sign-ins and changes to your account will be listed here."
  >
    <DataTable
      {columns}
      rows={list.items}
      rowKey={(e) => e.event_id}
      rowTestId={(e) => `activity-${e.event_id}`}
      label="Activity"
      stack
    >
      {#snippet cell(row, col)}
        {#if col.id === 'at'}
          {formatInstant(row.at)}
        {:else if col.id === 'what'}
          {row.summary}
        {:else if col.id === 'outcome'}
          <Chip tone={TONE[row.outcome] ?? 'neutral'}>{row.outcome_label}</Chip>
        {:else if col.id === 'device'}
          {row.device}
        {:else}
          {row.address ?? '—'}
        {/if}
      {/snippet}
    </DataTable>
  </PagedFrame>
</Section>
