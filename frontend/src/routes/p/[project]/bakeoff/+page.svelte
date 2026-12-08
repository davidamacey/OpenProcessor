<script lang="ts">
  import Button from '$components/ui/Button.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  /**
   * /bakeoff — model comparison (OpenProcessor #34 v2 wire).
   *
   * Pick eval datasets (export test splits, external frozen sets), pick
   * contenders (finished training runs, profile baselines, custom refs),
   * run in the on-demand evaluator, poll, then read the served model ×
   * dataset matrix and per-class comparison. Previous runs stay viewable.
   * State lives in `bakeoffController`; this file is layout.
   * See the bakeoff v2 UI plan.
   */
  import { onMount, onDestroy } from 'svelte';
  import { createBakeoffController } from '$lib/bakeoff/bakeoffController.svelte';
  import { formatInstant } from '$lib/format/date';
  import { rankMetricWords } from '$lib/bakeoff/view';
  import ResourceLinksRow from '$lib/components/ResourceLinksRow.svelte';
  import DatasetPicker from '$components/bakeoff/DatasetPicker.svelte';
  import ModelPicker from '$components/bakeoff/ModelPicker.svelte';
  import RunConfirmDialog from '$components/bakeoff/RunConfirmDialog.svelte';
  import RunStatusPanel from '$components/bakeoff/RunStatusPanel.svelte';
  import BakeoffMatrixTable from '$components/bakeoff/BakeoffMatrixTable.svelte';
  import ComparisonView from '$components/bakeoff/ComparisonView.svelte';

  const controller = createBakeoffController();
  const s = controller.state;

  let confirming = $state(false);

  const activeProfile = $derived(s.profiles.find((p) => p.name === s.profile) ?? null);
  const nModels = $derived(
    s.selectedRuns.length + s.selectedBaselines.length + s.customRefs.length,
  );
  const canRun = $derived(s.selectedDatasets.length > 0 && nModels > 0);
  // The runs list is served, so a reload still knows a comparison is queued or running.
  const liveRun = $derived(
    s.runs.find((r) => r.state === 'queued' || r.state === 'running'),
  );

  function datasetName(id: string): string {
    return s.datasets.find((d) => d.id === id)?.name ?? id;
  }

  const modelLabels = $derived([
    ...s.selectedRuns.map(
      (id) => s.trained.find((t) => t.run_id === id)?.display_name ?? id,
    ),
    ...s.selectedBaselines,
    ...s.customRefs.map((c) => c.display_name ?? c.name),
  ]);

  const resultDatasets = $derived(
    s.matrix?.datasets.map((d) => d.id) ??
      s.runs.find((r) => r.job_id === s.viewJob)?.datasets ??
      [],
  );

  async function confirmRun() {
    if (await controller.submit()) confirming = false;
  }

  onMount(() => void controller.init());
  onDestroy(() => controller.destroy());
</script>

<PageShell>
  <PageHeader
    title="Bake-off: model comparison"
    description="Score trained models and baselines on frozen test splits, per class, in the on-demand evaluator. Classes a model does not cover are shown, not hidden."
  >
    {#snippet actions()}
      <ResourceLinksRow />
    {/snippet}
  </PageHeader>

  {#if s.loadErrors.length}
    <ul
      class="mb-4 space-y-0.5 rounded border border-danger-line bg-danger-soft p-3 text-body text-danger-text"
      data-testid="load-errors"
    >
      {#each s.loadErrors as e, i (i)}<li>{e}</li>{/each}
    </ul>
  {/if}

  <section class="mb-6 rounded-lg border border-line bg-surface-1/50 p-4">
    <h2 class="mb-3 text-body font-medium text-fg-2">Set up a comparison</h2>

    <div class="mb-4 flex flex-wrap items-center gap-3 text-body">
      <label>
        <span class="text-fg-2">Profile</span>
        <select
          value={s.profile}
          onchange={(e) => void controller.setProfile(e.currentTarget.value)}
          class="ml-2 rounded border border-line-strong bg-surface-0 px-2 py-1 text-meta"
          data-testid="profile-select"
        >
          {#if !s.profiles.some((p) => p.name === s.profile)}
            <option value="">server default</option>
          {/if}
          {#each s.profiles as p (p.name)}
            <option value={p.name}>{p.name}{p.default ? ' (default)' : ''}</option>
          {/each}
        </select>
      </label>
      {#if activeProfile}
        <span
          class="text-meta text-fg-3"
          data-testid="profile-summary"
          title="A detection counts at confidence {activeProfile.op_conf}; boxes must overlap by {activeProfile.op_iou}; images are resized to {activeProfile.imgsz} px{activeProfile
            .class_filter.length
            ? `; classes: ${activeProfile.class_filter.join(', ')}`
            : ''}."
        >
          {activeProfile.description}{activeProfile.description ? ' · ' : ''}Ranked by
          {rankMetricWords(activeProfile.rank_metric)}
        </span>
      {/if}
    </div>
    {#if s.profileDefaultError}
      <p class="mb-3 text-meta text-warn-text" data-testid="profile-default-error">
        The configured default profile is invalid: {s.profileDefaultError}
      </p>
    {/if}

    <div class="grid gap-4 md:grid-cols-2">
      <div>
        <h3 class="mb-2 text-body font-medium text-fg-2">
          Datasets ({s.selectedDatasets.length}/{s.datasets.length})
        </h3>
        <div class="max-h-80 overflow-auto pr-1">
          <DatasetPicker
            datasets={s.datasets}
            selected={s.selectedDatasets}
            onToggle={(id, on) => void controller.setDatasetSelected(id, on)}
          />
        </div>
      </div>
      <div>
        <h3 class="mb-2 text-body font-medium text-fg-2">Models ({nModels})</h3>
        <div class="max-h-80 overflow-auto pr-1">
          <ModelPicker
            trained={s.trained}
            baselines={s.baselines}
            customRefs={s.customRefs}
            selectedRuns={s.selectedRuns}
            selectedBaselines={s.selectedBaselines}
            selectedDatasets={s.selectedDatasets}
            facts={s.facts}
            {datasetName}
            onToggleRun={controller.setRunSelected}
            onToggleBaseline={controller.setBaselineSelected}
            onAddCustom={controller.addCustom}
            onRemoveCustom={controller.removeCustom}
          />
        </div>
      </div>
    </div>

    <div class="mt-4 flex flex-wrap items-center gap-3">
      <Button
        variant="primary"
        disabled={!canRun || s.submitting || !!liveRun}
        disabledReason={s.submitting
          ? 'A comparison is being started.'
          : liveRun
            ? 'A comparison is already queued or running for this project.'
            : 'Select at least one dataset and one model.'}
        onclick={() => {
          s.runError = null;
          confirming = true;
        }}
        data-testid="run-open"
      >
        Run comparison
      </Button>
      {#if !canRun}
        <span class="text-meta text-fg-3">
          Select at least one dataset and one model.
        </span>
      {/if}
    </div>
  </section>

  {#if confirming}
    <RunConfirmDialog
      datasets={s.selectedDatasets.map(datasetName)}
      models={modelLabels}
      profile={s.profile}
      submitting={s.submitting}
      error={s.runError}
      onConfirm={() => void confirmRun()}
      onCancel={() => (confirming = false)}
    />
  {/if}

  {#if s.activeJob}
    <RunStatusPanel
      jobId={s.activeJob}
      status={s.activeStatus}
      accepted={s.accepted}
      {datasetName}
    />
  {/if}

  <div class="grid grid-cols-1 gap-6 md:grid-cols-[220px_minmax(0,1fr)]">
    <aside>
      <h2 class="mb-2 text-body font-medium text-fg-2">Previous runs</h2>
      <ul class="space-y-1" data-testid="runs-list">
        {#each s.runs as r (r.job_id)}
          <li>
            <button
              type="button"
              onclick={() => void controller.viewRun(r.job_id)}
              class="w-full rounded px-2 py-1 text-left text-meta hover:bg-surface-2 {s.viewJob ===
              r.job_id
                ? 'bg-surface-2'
                : ''}"
              data-job-id={r.job_id}
            >
              <div class="flex items-center justify-between gap-2">
                <code class="truncate" title={r.job_id}>{r.job_id}</code>
                <span class="shrink-0 text-fg-3">{r.state}</span>
              </div>
              <div class="text-caption text-fg-3">
                {r.models.length} model{r.models.length === 1 ? '' : 's'} × {r.datasets
                  .length} dataset{r.datasets.length === 1 ? '' : 's'}{r.profile
                  ? ` · ${r.profile}`
                  : ''}
              </div>
              <div class="text-caption text-fg-3">{formatInstant(r.started_at)}</div>
            </button>
          </li>
        {:else}
          <li class="text-meta text-fg-3">No comparison runs yet.</li>
        {/each}
      </ul>
    </aside>

    <section class="min-w-0" data-testid="results">
      {#if s.viewJob}
        <h2 class="mb-3 text-body font-medium text-fg-2">
          Results · <code>{s.viewJob}</code>
        </h2>
        {#if s.matrixError}
          <p
            class="mb-3 rounded border border-danger-line bg-danger-soft p-3 text-body text-danger-text"
          >
            {s.matrixError}
          </p>
        {/if}
        {#if s.matrix && s.matrix.models.length}
          <div class="mb-6">
            <BakeoffMatrixTable matrix={s.matrix} {datasetName} />
          </div>
        {/if}
        {#if resultDatasets.length > 1}
          <div class="mb-3 flex flex-wrap gap-1" role="tablist">
            {#each resultDatasets as id (id)}
              <button
                type="button"
                role="tab"
                aria-selected={s.viewDataset === id}
                class="rounded px-2 py-1 text-meta {s.viewDataset === id
                  ? 'bg-surface-3 text-fg-1'
                  : 'bg-surface-1 text-fg-2 hover:bg-surface-2'}"
                onclick={() => void controller.setViewDataset(id)}
              >
                {datasetName(id)}
              </button>
            {/each}
          </div>
        {/if}
        <ComparisonView
          comparison={s.comparison}
          legacy={s.comparisonLegacy}
          error={s.comparisonError}
          loading={s.loadingResults}
        />
      {:else}
        <p class="text-body text-fg-3">Select a run to view its results.</p>
      {/if}
    </section>
  </div>
</PageShell>
