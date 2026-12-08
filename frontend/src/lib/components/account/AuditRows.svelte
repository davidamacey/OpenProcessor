<script lang="ts">
  /**
   * Audit rows as a table, for a person's own activity and for the administrator's log: when,
   * what happened, the result, the device and the address, each in the server's words. The
   * administrator's log adds the event kind and who did it (`byPerson`).
   */
  import Chip from '$components/ui/Chip.svelte';
  import DataTable, { type Column } from '$components/ui/DataTable.svelte';
  import type { AuditEventView } from '$lib/api_account';
  import { formatInstant } from '$lib/format/date';

  interface Props {
    rows: AuditEventView[];
    label: string;
    testIdPrefix: string;
    byPerson?: boolean;
  }
  let { rows, label, testIdPrefix, byPerson = false }: Props = $props();

  const columns = $derived<Column<AuditEventView>[]>([
    { id: 'at', label: 'When' },
    ...(byPerson
      ? [
          { id: 'kind', label: 'Event' },
          { id: 'who', label: 'Person' },
        ]
      : []),
    { id: 'what', label: 'What happened' },
    { id: 'outcome', label: 'Result' },
    { id: 'device', label: 'Device' },
    { id: 'address', label: 'Address' },
  ]);
  const TONE: Record<string, 'success' | 'warn' | 'danger'> = {
    ok: 'success',
    refused: 'warn',
    failed: 'danger',
  };
</script>

<DataTable
  {columns}
  {rows}
  rowKey={(e) => e.event_id}
  rowTestId={(e) => `${testIdPrefix}-${e.event_id}`}
  {label}
  stack
  stackUntil={byPerson ? '7xl' : '4xl'}
>
  {#snippet cell(row, col)}
    {#if col.id === 'at'}
      {formatInstant(row.at)}
    {:else if col.id === 'kind'}
      {row.kind_label}
    {:else if col.id === 'who'}
      {row.actor_name ?? '—'}
      {#if row.subject_name && row.subject_name !== row.actor_name}
        <span class="block text-meta text-fg-2">about {row.subject_name}</span>
      {/if}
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
