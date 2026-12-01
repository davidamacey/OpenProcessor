<script lang="ts">
  /** The encoders this deployment can serve, as the catalog serves them; an unavailable one shows why. */
  import CopyId from '$components/ui/CopyId.svelte';
  import DataTable, { type Column } from '$components/ui/DataTable.svelte';
  import type { EmbeddingModelEntry } from '$lib/types_embeddingSpaces';

  interface Props {
    models: EmbeddingModelEntry[];
  }

  let { models }: Props = $props();

  const columns: Column<EmbeddingModelEntry>[] = [
    { id: 'encoder', label: 'Encoder', value: (m) => m.display_name },
    { id: 'modalities', label: 'Modalities', value: (m) => m.modalities.join(', ') },
    { id: 'native', label: 'Native size', numeric: true, value: (m) => m.native_dim },
    { id: 'smaller', label: 'Smaller sizes' },
    { id: 'licence', label: 'Licence', value: (m) => m.licence_label },
    { id: 'available', label: 'Available', value: (m) => m.availability_label },
  ];
</script>

<section class="surface min-w-0 p-4" aria-label="Encoders" data-testid="model-table">
  <h2 class="mb-2 text-title font-semibold">Encoders this deployment can serve</h2>
  <DataTable
    {columns}
    rows={models}
    rowKey={(m) => `${m.model_key}@${m.version}`}
    label="Encoders"
    maxHeightClass="max-h-none"
  >
    {#snippet cell(m, col)}
      {#if col.id === 'encoder'}
        <span
          class="inline-flex min-w-32 items-center gap-1 text-meta"
          data-testid="model-row"
          data-model={m.model_key}
        >
          {m.display_name}
          <CopyId what="Encoder id" value="{m.model_key} v{m.version}" />
        </span>
      {:else if col.id === 'modalities'}
        <span class="text-meta">{m.modalities.join(', ')}</span>
      {:else if col.id === 'native'}
        <span class="text-meta">{m.native_dim_label}</span>
      {:else if col.id === 'smaller'}
        <span class="block min-w-24 text-meta tabular-nums">{m.smaller_sizes_label}</span>
      {:else if col.id === 'licence'}
        <span class="block min-w-28 whitespace-normal text-meta">{m.licence_label}</span>
      {:else if col.id === 'available'}
        <span
          class="block min-w-32 whitespace-normal text-meta {m.available
            ? ''
            : 'text-warn-text'}"
        >
          {m.availability_label}
        </span>
      {/if}
    {/snippet}
  </DataTable>
</section>
