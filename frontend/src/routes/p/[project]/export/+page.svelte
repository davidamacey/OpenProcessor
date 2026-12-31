<script lang="ts">
  /**
   * /export: dataset stats per class, the test-holdout freeze, and the
   * YOLO export. The export run and the freeze live in `$lib/export/`
   * controllers; the sections in `$lib/components/export/` render them.
   */
  import { exportStatus, getTestHoldoutStats, listDatasets } from '$lib/api_export';
  import { getStats } from '$lib/api_stats';
  import { humanizeId } from '$lib/humanizeId';
  import type { TestHoldoutStats } from '$lib/types_export';
  import type { StatsSummary } from '$lib/types_health';
  import {
    buildExportRows,
    registryArtifactsAvailable,
  } from '$lib/export/exportDatasetRows';
  import { createExportRunController } from '$lib/export/exportRunController.svelte';
  import { createFreezeHoldoutController } from '$lib/export/freezeHoldoutController.svelte';
  import ValidatedRatioNotice from '$lib/components/labelConfirmation/ValidatedRatioNotice.svelte';
  import HoldoutStatusCard from '$components/export/HoldoutStatusCard.svelte';
  import ExportClassTable from '$components/export/ExportClassTable.svelte';
  import ExportControls from '$components/export/ExportControls.svelte';
  import ExportRunModal from '$components/export/ExportRunModal.svelte';
  import TrainingSetSection from '$components/export/TrainingSetSection.svelte';
  import FreezeHoldoutModal from '$components/export/FreezeHoldoutModal.svelte';
  import Button from '$components/ui/Button.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import { keyboardStore } from '$stores/keyboard.svelte';
  import { newerExportLeftImagesOut } from '$lib/train/trainDisplay';

  $effect(() => {
    keyboardStore.setScope('export');
  });

  // ---- data --------------------------------------------------------------

  let stats = $state<StatsSummary | null>(null);
  let holdout = $state<TestHoldoutStats | null>(null);
  let loading = $state<boolean>(false);
  // The Gap column first, the order this table opens in; the server sorts every request.
  let classSort = $state<string>('trainable_gap');
  let error = $state<string | null>(null);

  const run = createExportRunController(loadAll);
  const freeze = createFreezeHoldoutController(loadAll);
  // m15 (2026-09-24 interactive pass): the registry download buttons used
  // to gate on `exportState?.status === 'success'` alone, which is a
  // single shared job-status slot (see m28's dashboard finding) and
  // stayed "success" even with no *current* frozen multi-class (`yolo`)
  // export on disk — so the buttons looked enabled and 404ed. Gated on
  // the served `GET {API_PREFIX}/export/datasets` list instead.
  let hasMulticlassExport = $state<boolean>(false);
  let newerLeftOut = $state<boolean>(false);

  async function loadAll(): Promise<void> {
    loading = true;
    error = null;
    try {
      const [s, h, e, d] = await Promise.allSettled([
        getStats({ sort: classSort }),
        getTestHoldoutStats(),
        exportStatus(),
        listDatasets({ kind: 'yolo' }),
      ]);
      stats = s.status === 'fulfilled' ? s.value : null;
      holdout = h.status === 'fulfilled' ? h.value : null;
      run.exportState = e.status === 'fulfilled' ? e.value : null;
      hasMulticlassExport = registryArtifactsAvailable(
        d.status === 'fulfilled' ? d.value.datasets : null,
        run.exportState,
      );
      newerLeftOut =
        d.status === 'fulfilled' && newerExportLeftImagesOut(d.value.datasets ?? []);
      if (s.status === 'rejected' && h.status === 'rejected') {
        error = 'API unavailable';
      }
    } finally {
      loading = false;
    }
  }

  async function resortClasses(sort: string): Promise<void> {
    classSort = sort;
    await loadAll();
  }

  $effect(() => {
    void loadAll();
    return () => {
      run.dispose();
    };
  });

  // ---- dataset rows ------------------------------------------------------

  const rows = $derived(buildExportRows(stats?.per_class, holdout));

  // ---- source distribution ----------------------------------------------

  const hddSources = $derived(stats?.by_source ?? []);
</script>

<PageShell class="flex flex-col gap-4">
  <PageHeader title="Export dataset">
    {#snippet actions()}
      <Button icon="refresh-cw" onclick={() => void loadAll()} disabled={loading}>
        {loading ? 'Refreshing…' : 'Refresh'}
      </Button>
    {/snippet}
  </PageHeader>

  {#if stats && stats.dataset_error == null}
    <ValidatedRatioNotice validated={stats.validated_crops} total={stats.total_crops} />
  {/if}

  <HoldoutStatusCard {holdout} {rows} onFreeze={freeze.openFreeze} />

  <!-- HDD source distribution -->
  {#if stats?.dataset_error}
    <section class="surface border-warn/40 bg-warn/10 p-3 text-meta text-warn-text">
      Dataset totals unavailable: {stats.dataset_error}
    </section>
  {:else if hddSources.length > 0}
    <section class="surface p-4">
      <h2 class="mb-2 text-body font-semibold text-fg-2">Source distribution</h2>
      <ul class="flex flex-wrap gap-2 text-meta">
        {#each hddSources as src (src.key)}
          <li class="rounded-md border border-line-strong bg-surface-1/40 px-2 py-1">
            <span class="text-fg-2" title={src.key}>{humanizeId(src.key)}</span>
            <span class="ml-1 text-fg-3">{src.doc_count.toLocaleString()}</span>
          </li>
        {/each}
      </ul>
    </section>
  {/if}

  <ExportClassTable
    {rows}
    {loading}
    {error}
    blockBelow={stats?.thresholds?.block_below ?? null}
    sortApplied={stats?.sort_applied ?? null}
    sortOptions={stats?.sort_options ?? []}
    onSort={(sort) => void resortClasses(sort)}
  />

  <TrainingSetSection exportState={run.exportState} onchanged={loadAll} />

  <ExportControls {run} {hasMulticlassExport} {newerLeftOut} />
</PageShell>

<ExportRunModal {run} />

<FreezeHoldoutModal {freeze} />
