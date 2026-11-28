<script lang="ts">
  /**
   * /train's training cohorts: one compact table, a row per class and a column per cohort, every
   * count served by `GET /training_cohorts/summary` in a single request. A count opens that
   * class's preview of the cohort in a Drawer (never inline), so a hundred classes stay one
   * screen. Empty rows are hidden by default.
   */
  import { onMount } from 'svelte';
  import { formatTotal } from '$lib/format/count';
  import SlotCard from '$components/SlotCard.svelte';
  import CropCard from '$components/CropCard.svelte';
  import Button from '$components/ui/Button.svelte';
  import Card from '$components/ui/Card.svelte';
  import DataTable, { type Column } from '$components/ui/DataTable.svelte';
  import Drawer from '$components/ui/Drawer.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { CohortRow } from '$lib/api_train';
  import type { RegionBrowseItem } from '$lib/api_regions';
  import type { Crop } from '$lib/types';
  import {
    UNDECIDED_ID,
    type TrainCohortsController,
  } from '$lib/train/trainCohortsController.svelte';

  interface Props {
    ctl: TrainCohortsController;
  }
  let { ctl }: Props = $props();

  onMount(() => {
    const abort = new AbortController();
    void ctl.load(abort.signal);
    return () => abort.abort();
  });

  const columns = $derived<Column<CohortRow>[]>([
    { id: 'class', label: 'Class', value: (r) => r.display_name },
    // What is still detector-only comes first: it is what the user labels next.
    ...[...(ctl.summary?.cohorts ?? [])]
      .sort((a, b) => Number(b.id === UNDECIDED_ID) - Number(a.id === UNDECIDED_ID))
      .map((c) => ({
        id: c.id,
        label: `${c.label} (${formatTotal(c.total, c.total_capped, c.total_unknown)})`,
        title: c.description,
        numeric: true,
        acts: true,
        value: (r: CohortRow) =>
          r.counts_unknown.includes(c.id)
            ? Number.MAX_SAFE_INTEGER
            : (r.counts[c.id] ?? 0),
      })),
  ]);
  const unknown = (r: CohortRow, id: string) => r.counts_unknown.includes(id);
  const fmt = (r: CohortRow, id: string) =>
    unknown(r, id) ? 'many' : (r.counts[id] ?? 0).toLocaleString();
  const hiddenText = $derived(
    `${ctl.hiddenEmpty} ${ctl.hiddenEmpty === 1 ? 'class' : 'classes'} with no candidates hidden.`,
  );
  const picked = $derived(ctl.selected);
</script>

<Card padded={false} data-testid="training-cohorts">
  <header class="flex flex-wrap items-center gap-3 border-b border-line px-4 py-3">
    <div class="min-w-0 grow">
      <h2 class="text-title font-semibold text-fg-1">Training cohorts</h2>
      <p class="text-meta text-fg-3">
        Slices of the dataset for the next training cycle, per class. Open a count to
        preview it.
      </p>
    </div>
    <input
      type="search"
      class="input w-48"
      placeholder="Filter classes"
      aria-label="Filter classes"
      bind:value={ctl.filter}
      data-testid="cohorts-filter"
    />
    <label class="flex items-center gap-1.5 text-control text-fg-2">
      <input
        type="checkbox"
        bind:checked={ctl.hideEmpty}
        data-testid="cohorts-hide-empty"
      />
      Hide empty
    </label>
    <Button
      size="sm"
      icon="refresh-cw"
      onclick={() => void ctl.load()}
      loading={ctl.loading}
    >
      Refresh counts
    </Button>
  </header>

  <div class="p-4">
    {#if ctl.failure}
      <ErrorState
        title="Training cohorts unavailable"
        error={ctl.failure}
        onretry={() => void ctl.load()}
      />
    {:else if !ctl.summary}
      <Skeleton lines={4} />
    {:else if ctl.summary.rows.length === 0}
      <EmptyState
        title="No classes yet"
        description="Cohorts are counted per class. Create classes first."
      />
    {:else}
      <DataTable
        {columns}
        rows={ctl.rows}
        rowKey={(r) => `${r.kind}:${r.class_id ?? r.class_name}`}
        label="Training cohorts by class"
        initialSort={ctl.summary.cohorts.some((c) => c.id === UNDECIDED_ID)
          ? { column: UNDECIDED_ID, dir: 'desc' }
          : { column: 'class', dir: 'asc' }}
      >
        {#snippet cell(row, col)}
          {#if col.id === 'class'}
            <span class="text-fg-1" title={row.class_name}>{row.display_name}</span>
            {#if row.kind === 'detector'}
              <span
                class="ml-1 text-caption text-fg-3"
                title="A label the detector named that the registry has no class for"
              >
                detector label
              </span>
            {/if}
          {:else}
            {@const column = ctl.summary!.cohorts.find((c) => c.id === col.id)!}
            {@const text = fmt(row, col.id)}
            {#if ctl.previewable(row, column)}
              <button
                type="button"
                class="link-cell"
                onclick={() => void ctl.openPreview(row, column)}
                aria-label="Preview {text} {column.label} for {row.display_name}"
              >
                {text}
              </button>
            {:else}
              <span
                class={!unknown(row, col.id) && row.counts[col.id] === 0
                  ? 'text-fg-3'
                  : 'text-fg-1'}
              >
                {text}
              </span>
            {/if}
          {/if}
        {/snippet}
      </DataTable>
      {#if ctl.rows.length === 0}
        <p class="mt-3 text-meta text-fg-3" data-testid="cohorts-no-match">
          No class matches the filter.
        </p>
      {/if}
      {#if ctl.hiddenEmpty > 0}
        <p class="mt-2 text-meta text-fg-3" data-testid="cohorts-hidden">
          {hiddenText}
        </p>
      {/if}
    {/if}
  </div>
</Card>

{#if picked}
  <Drawer
    label="{picked.column.label}: {picked.row.display_name}"
    side="right"
    widthClass="w-[40rem]"
    onclose={ctl.closePreview}
  >
    <div class="p-4" data-testid="cohort-preview">
      <p class="mb-3 text-meta text-fg-3">{picked.column.description}</p>
      {#if ctl.cohortPreviewError}
        <ErrorState
          title="Preview failed"
          message={ctl.cohortPreviewError}
          onretry={() => void ctl.openPreview(picked.row, picked.column)}
        />
      {:else if ctl.cohortPreviewLoading && ctl.cohortPreview.length === 0}
        <Skeleton lines={3} />
      {:else if ctl.cohortPreview.length === 0}
        <p class="text-body text-fg-3">
          No rows match this cohort yet. The re-detection drain may still be populating
          provenance.
        </p>
      {:else}
        <div class="grid grid-cols-2 gap-2 sm:grid-cols-3">
          {#each ctl.cohortPreview as item ('row_key' in item ? item.row_key : item.id)}
            {#if picked.column.row_kind === 'region'}
              {@const cohortSlot = ctl.regionSlotForGroup(picked.row)}
              {#if cohortSlot}
                <SlotCard
                  crop={item as RegionBrowseItem}
                  slot={cohortSlot}
                  onclick={(p) => ctl.openCohortItem(picked.row, picked.column, p)}
                  onreprocessed={() => void ctl.openPreview(picked.row, picked.column)}
                  compact
                />
              {/if}
            {:else}
              <CropCard
                crop={item as Crop}
                onclick={(c) => ctl.openCohortItem(picked.row, picked.column, c)}
                onreprocessed={() => void ctl.openPreview(picked.row, picked.column)}
              />
            {/if}
          {/each}
        </div>
      {/if}
    </div>
  </Drawer>
{/if}
