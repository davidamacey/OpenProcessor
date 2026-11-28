<!--
  W10 import and lock provenance rows for `CropMetaPanel`'s main <dl>.
  Renders <dt>/<dd> pairs, or nothing. Every value is the served one; a
  row appears only when it carries a value. `proposal_chain` strings are
  shown verbatim (question C-4: their format is not documented).
-->
<script lang="ts">
  import { resolve } from '$app/paths';
  import { datasetsAvailability } from '$lib/datasets/datasetsAvailability.svelte';
  import { formatInstant } from '$lib/format/date';
  import { projectHref } from '$lib/projectPaths';
  import type { Crop } from '$lib/types';

  let { crop }: { crop: Crop } = $props();

  const importIds = $derived(crop.import_ids ?? []);
  const chain = $derived(crop.proposal_chain ?? []);

  // Only an item that names an import needs to know whether the import
  // pages exist.
  $effect(() => {
    if (importIds.length > 0) void datasetsAvailability.init();
  });
  const linkable = $derived(datasetsAvailability.available === true);
</script>

{#if crop.label_locked}
  <dt class="text-fg-3">Label</dt>
  <dd class="text-fg-1" data-testid="import-label-locked">Locked</dd>
{/if}
{#if crop.dataset_split}
  <dt class="text-fg-3">Dataset split</dt>
  <dd class="text-fg-1" data-testid="import-split">{crop.dataset_split}</dd>
{/if}
{#if importIds.length > 0}
  <dt class="text-fg-3">Imports</dt>
  <dd class="flex flex-wrap gap-x-2 text-fg-1" data-testid="import-ids">
    {#each importIds as id (id)}
      {#if linkable}
        <a
          class="text-accent-text underline hover:text-accent-text"
          href={resolve(projectHref(`/ingest/imports/${encodeURIComponent(id)}`))}
        >
          <code>{id}</code>
        </a>
      {:else}
        <code>{id}</code>
      {/if}
    {/each}
  </dd>
{/if}
{#if crop.imported_at}
  <dt class="text-fg-3">Imported</dt>
  <dd class="text-fg-2 tabular-nums" title={crop.imported_at} data-testid="import-at">
    {formatInstant(crop.imported_at)}
  </dd>
{/if}
{#if crop.proposed_by_import}
  <dt class="text-fg-3">Proposed by import</dt>
  <dd class="text-fg-1" data-testid="import-proposed-by">
    <code>{crop.proposed_by_import}</code>
  </dd>
{/if}
{#if crop.on_negative_frame}
  <dt class="text-fg-3">Negative frame</dt>
  <dd class="text-fg-1" data-testid="import-negative-frame">on a negative frame</dd>
{/if}
{#if crop.import_standalone_region}
  <dt class="text-fg-3">Standalone region</dt>
  <dd class="text-fg-1" data-testid="import-standalone-region">
    imported without a parent item
  </dd>
{/if}
{#if chain.length > 0}
  <dt class="text-fg-3">Proposal chain</dt>
  <dd class="flex flex-wrap gap-1" data-testid="import-proposal-chain">
    {#each chain as step, i (i)}
      <span
        class="rounded border border-line-strong bg-surface-2/60 px-1 text-caption text-fg-2"
      >
        {step}
      </span>
    {/each}
  </dd>
{/if}
