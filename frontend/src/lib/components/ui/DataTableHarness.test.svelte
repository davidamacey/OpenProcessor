<script lang="ts">
  import DataTable, { type Column } from './DataTable.svelte';

  interface Row {
    name: string;
    n: number;
  }
  const rows: Row[] = [
    { name: 'cog', n: 9 },
    { name: 'bolt', n: 2 },
    { name: 'person', n: 30 },
  ];
  interface Server {
    applied: { column: string; dir: 'asc' | 'desc' } | null;
    onSort: (column: string) => void;
  }
  // `server` set: the table is sorted by its caller (only Class and Note are orderable there, whatever the columns' own `value`).
  let {
    withActs = false,
    stack = false,
    inherit = false,
    stackUntil,
    server,
  }: {
    withActs?: boolean;
    stack?: boolean;
    /** Leave `stack` to the table's own default. */
    inherit?: boolean;
    stackUntil?: '4xl' | '7xl';
    server?: Server;
  } = $props();
  const base: Column<Row>[] = [
    { id: 'name', label: 'Class', value: (r) => r.name },
    { id: 'n', label: 'Items', value: (r) => r.n, numeric: true },
    { id: 'note', label: 'Note' },
    { id: 'long', label: 'Long', full: (r) => `The full name of ${r.name}` },
  ];
  const columns = $derived(
    withActs ? [...base, { id: 'act', label: 'Actions', acts: true }] : base,
  );
</script>

<DataTable
  {columns}
  {rows}
  rowKey={(r) => r.name}
  rowTestId={(r) => `row-${r.name}`}
  label="Test table"
  stack={inherit ? undefined : stack}
  {stackUntil}
  serverSort={server && {
    applied: server.applied,
    sortable: (c) => c.id === 'name' || c.id === 'note',
    onSort: (c) => server.onSort(c.id),
  }}
>
  {#snippet cell(row, col)}
    {col.id === 'name'
      ? row.name
      : col.id === 'n'
        ? row.n
        : col.id === 'long'
          ? 'cut'
          : col.id === 'act'
            ? 'More'
            : ''}
  {/snippet}
</DataTable>
