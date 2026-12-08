<script lang="ts">
  /** The per-class object counts of one export, a class missing from train or val flagged. */
  import DataTable, { type Column } from '$components/ui/DataTable.svelte';
  import type { ExportClassSplitCounts } from '$lib/types_export';

  interface Props {
    rows: readonly ExportClassSplitCounts[];
    /** Wrapper spacing and height cap. */
    class?: string;
  }

  let { rows, class: className = '' }: Props = $props();

  type Row = ExportClassSplitCounts;
  const columns: Column<Row>[] = [
    { id: 'class', label: 'Class', value: (c) => c.class_name },
    { id: 'train', label: 'Train (objects)', numeric: true, value: (c) => c.train },
    { id: 'val', label: 'Val (objects)', numeric: true, value: (c) => c.val },
    { id: 'test', label: 'Test (objects)', numeric: true, value: (c) => c.test },
  ];
  const missing = (c: Row): boolean => c.train === 0 || c.val === 0;
</script>

<div class={className} data-testid="class-split-table">
  <DataTable
    {columns}
    rows={[...rows]}
    rowKey={(c) => String(c.class_id)}
    label="Objects per class and split"
    maxHeightClass="max-h-none"
  >
    {#snippet cell(c, col)}
      <span
        class="text-meta {missing(c) ? 'text-danger-text' : 'text-fg-2'}"
        data-missing={missing(c) ? 'true' : undefined}
      >
        {#if col.id === 'class'}
          {c.class_name}
        {:else if col.id === 'train'}
          {c.train.toLocaleString()}
        {:else if col.id === 'val'}
          {c.val.toLocaleString()}
        {:else}
          {c.test.toLocaleString()}
        {/if}
      </span>
    {/snippet}
  </DataTable>
</div>
