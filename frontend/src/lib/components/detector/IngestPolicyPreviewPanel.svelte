<!--
  The served cost preview of the policy draft (`POST /ingest/policy/preview`).
  It describes the detections ALREADY STORED; the policy changes only future
  ingests. Every number is the served one.
-->
<script lang="ts">
  import DataTable, { type Column } from '$components/ui/DataTable.svelte';
  import type { IngestPolicyEditor } from '$lib/detector/ingestPolicyController.svelte';

  let { editor }: { editor: IngestPolicyEditor } = $props();

  type ClassRow = NonNullable<IngestPolicyEditor['preview']>['by_class'][number];
  const columns: Column<ClassRow>[] = [
    { id: 'class', label: 'Class', value: (c) => c.display_name },
    {
      id: 'embed',
      label: 'Would embed',
      numeric: true,
      value: (c) => c.would_embed,
    },
    {
      id: 'not',
      label: 'Would not',
      numeric: true,
      value: (c) => c.would_not_embed,
    },
  ];

  const p = $derived(editor.preview);
  const summary = $derived(
    p
      ? `${p.would_embed} of ${p.total_items} stored detections would be embedded, about ${p.estimated_vector_mb} MB`
      : '',
  );
  const labeledText = $derived(
    p
      ? `Of those, ${p.embedded_because_labeled} embed only because a human or validated label always embeds.`
      : '',
  );
</script>

<section class="surface space-y-2 p-4" data-testid="policy-preview">
  <h2 class="text-body font-semibold">Cost preview</h2>
  <p class="text-meta text-fg-3">
    For detections already stored; the policy changes only future ingests.
  </p>
  {#if editor.previewError}
    <p class="text-meta text-danger-text" data-testid="policy-preview-error">
      {editor.previewError}
    </p>
  {:else if p}
    {#if editor.previewStale}
      <p class="text-meta text-warn-text" data-testid="policy-preview-stale">
        Recomputing for the edited policy; the figures below are for the previous one.
      </p>
    {/if}
    <p
      class="text-body text-fg-1 {editor.previewStale ? 'opacity-40' : ''}"
      data-testid="policy-preview-summary"
    >
      {summary}
    </p>
    <p class="text-meta text-fg-2" data-testid="policy-preview-labeled">
      {labeledText}
    </p>
    {#if p.truncated}
      <p class="text-meta text-fg-2" data-testid="policy-preview-truncated">
        Estimated from {p.scanned} detections.
      </p>
    {/if}
    {#if p.by_class.length > 0}
      <div data-testid="policy-preview-classes">
        <DataTable
          {columns}
          rows={p.by_class}
          rowKey={(c) => c.name}
          label="Would embed, by class"
          maxHeightClass="max-h-80"
          stack
        >
          {#snippet cell(row, col)}
            {#if col.id === 'class'}
              <span class="text-fg-1">{row.display_name}</span>
            {:else if col.id === 'embed'}
              {row.would_embed.toLocaleString()}
            {:else}
              {row.would_not_embed.toLocaleString()}
            {/if}
          {/snippet}
        </DataTable>
      </div>
    {/if}
  {:else if editor.previewing}
    <p class="text-meta text-fg-3">Estimating...</p>
  {/if}
</section>
