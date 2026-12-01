<script lang="ts">
  import Button from '$components/ui/Button.svelte';
  import DataTable, { type Column } from '$components/ui/DataTable.svelte';
  import { jobPhase } from '$lib/jobs/jobPhase';
  import { apiErrorText } from '$lib/api_errors';
  /**
   * "Curation scores" card — `/settings` (docs/design/
   * frontend-coverage-audit-2026-09-24.md §G10). Per-scorer coverage
   * from `GET {API_PREFIX}/scores/coverage`, a "Compute" action (all
   * scorers or a per-scorer selection) that follows `EmbeddingPlot`'s
   * rebuild-job pattern (`EmbeddingPlot.svelte:294-346`: idempotent
   * job-poll, adopt-in-flight-on-mount, explicit Cancel), and
   * `/settings`' own confirm-before-write convention (a deployment-wide
   * operation, never fired straight off a click).
   *
   * A failed coverage load shows the error with a retry.
   *
   * Scorer ids are never hardcoded — every id this card can select or
   * display comes from `Object.keys(coverage)`, per the task brief.
   */

  import {
    cancelScores,
    computeScores,
    getScoresCoverage,
    getScoresStatus,
    type ScoreCoverageEntry,
    type ScoresCoverage,
    type ScoresJob,
  } from '$lib/api_scores';
  import {
    classifyScoresPoll,
    formatCoverageCounts,
    formatCoveragePct,
  } from '$lib/scores';
  import { strategiesStore } from '$stores/strategies.svelte';
  import { toastStore } from '$stores/toast.svelte';
  import Modal from '$components/Modal.svelte';

  const JOB_POLL_MS = 3000;

  let coverage = $state<ScoresCoverage>({});
  let loading = $state(false);
  let loadError = $state<string | null>(null);

  let selected = $state<Record<string, boolean>>({});
  let job = $state<ScoresJob | null>(null);
  let computeError = $state<string | null>(null);
  let starting = $state(false);
  let cancelling = $state(false);
  let jobPoll: ReturnType<typeof setInterval> | null = null;

  /** `null` = "Compute all" (sends `scorers: null`); an array = the
   *  operator's checked subset. Set by `openConfirm`. */
  let confirmScorers = $state<string[] | null | undefined>(undefined);

  const scorerIds = $derived(Object.keys(coverage));
  const nameOf = (id: string): string => coverage[id]?.label ?? id;
  const columns: Column<{ id: string; entry: ScoreCoverageEntry }>[] = [
    { id: 'select', label: 'Select' },
    { id: 'scorer', label: 'Score', value: (r) => r.entry.label },
    {
      id: 'counts',
      label: 'Scored of total',
      numeric: true,
      value: (r) => r.entry.n_scored,
    },
    { id: 'coverage', label: 'Coverage', numeric: true, value: (r) => r.entry.pct },
  ];
  const selectedIds = $derived(scorerIds.filter((id) => selected[id]));

  async function loadCoverage(): Promise<void> {
    loading = true;
    try {
      coverage = await getScoresCoverage();
      loadError = null;
    } catch (e) {
      if ((e as Error)?.name === 'AbortError') return;
      loadError = apiErrorText(e) ?? 'failed to load curation-score coverage';
    } finally {
      loading = false;
    }
  }

  /** Adopt a compute job already in flight (another tab, or before a
   *  reload) — same shape as EmbeddingPlot's adoption effect. */
  async function adoptInFlightJob(): Promise<void> {
    try {
      const st = await getScoresStatus();
      if (jobPhase(st.status) === 'active') {
        job = st;
        startJobPoll();
      }
    } catch {
      // Transient failure — nothing to adopt.
    }
  }

  function stopJobPoll(): void {
    if (jobPoll) clearInterval(jobPoll);
    jobPoll = null;
  }

  // `destroyed` is set by the effect cleanup: an adopt read that resolves
  // after unmount must not start a poll nothing would ever stop. `polling`
  // keeps a read slower than the interval from overlapping the next one.
  let destroyed = false;
  let polling = false;

  async function pollJob(): Promise<void> {
    if (polling) return;
    polling = true;
    let st: ScoresJob;
    try {
      st = await getScoresStatus();
    } catch {
      return; // transient — keep polling
    } finally {
      polling = false;
    }
    if (destroyed || jobPoll === null) return;
    const outcome = classifyScoresPoll(st.status);
    if (outcome === 'running') {
      job = st;
      return;
    }
    job = null;
    stopJobPoll();
    if (outcome === 'completed') {
      toastStore.success('Curation scores computed.');
      await loadCoverage();
      // /methods' field_coverage is derived from the same OpenSearch
      // fields this job just wrote — invalidate the cache so any
      // mounted StrategyBar picks the now-nonzero coverage up without a
      // full page reload (same call `/settings`' own save flow makes).
      strategiesStore.reset();
      void strategiesStore.init();
    } else if (outcome === 'failed') {
      computeError = st.error ?? 'scoring job failed';
    }
    // 'cancelled' — no toast/error, the operator asked for this.
  }

  function startJobPoll(): void {
    stopJobPoll();
    if (destroyed) return;
    jobPoll = setInterval(() => void pollJob(), JOB_POLL_MS);
  }

  $effect(() => {
    destroyed = false;
    void (async () => {
      await loadCoverage();
      if (loadError === null) await adoptInFlightJob();
    })();
    return () => {
      destroyed = true;
      stopJobPoll();
    };
  });

  function toggleScorer(id: string): void {
    selected = { ...selected, [id]: !selected[id] };
  }

  function openConfirmAll(): void {
    confirmScorers = null;
  }

  function openConfirmSelected(): void {
    if (selectedIds.length === 0) return;
    confirmScorers = [...selectedIds];
  }

  function closeConfirm(): void {
    confirmScorers = undefined;
  }

  async function confirmCompute(): Promise<void> {
    if (confirmScorers === undefined || starting || job) return;
    const scorers = confirmScorers;
    starting = true;
    computeError = null;
    try {
      job = await computeScores(scorers);
      startJobPoll();
      toastStore.info(
        scorers === null
          ? 'Computing every enabled curation score…'
          : `Computing ${scorers.map(nameOf).join(', ')}…`,
      );
    } catch (e) {
      const detail = apiErrorText(e);
      computeError = detail;
      toastStore.error(`Compute failed: ${detail}`);
    } finally {
      starting = false;
      confirmScorers = undefined;
    }
  }

  async function cancelCompute(): Promise<void> {
    if (cancelling) return;
    cancelling = true;
    try {
      await cancelScores();
      toastStore.info('Curation-score compute cancelled.');
    } catch (e) {
      toastStore.error(`Cancel failed: ${apiErrorText(e)}`);
    } finally {
      job = null;
      stopJobPoll();
      cancelling = false;
    }
  }
</script>

<section class="surface flex flex-col gap-4 p-5">
  <div class="flex flex-wrap items-center gap-3">
    <h2 class="text-title font-semibold">Scorer coverage</h2>
    <span class="grow"></span>
    <button
      type="button"
      class="btn"
      onclick={() => void loadCoverage()}
      disabled={loading}
    >
      {loading ? 'Loading…' : 'Refresh'}
    </button>
  </div>

  <!-- The Uncertainty and Model Disagreements queues are driven by a trained model's
         predictions, not by these scorers. -->
  <p class="text-meta text-fg-2" data-testid="scores-intro">
    Scores are worked out when you ask, not automatically. A review sort by score has
    nothing to sort by until that score has been computed once. The mistakenness score
    also needs predictions from a trained model; if they are missing, Compute says so
    below. The Uncertainty and Model Disagreements queues do not need these scores: they
    fill from a trained model's predictions (check a finished training run on the Train
    page).
  </p>

  {#if loadError}
    <p
      class="rounded border border-danger/40 bg-danger/10 px-3 py-2 text-meta text-danger-text"
    >
      {loadError}
    </p>
  {/if}

  {#if scorerIds.length === 0 && !loading}
    <p class="text-body text-fg-3">No scorers advertised.</p>
  {:else}
    <DataTable
      {columns}
      rows={scorerIds.map((id) => ({ id, entry: coverage[id]! }))}
      rowKey={(r) => r.id}
      label="Scorer coverage"
      maxHeightClass="max-h-none"
    >
      {#snippet cell(r, col)}
        {#if col.id === 'select'}
          <label
            class="flex min-h-6 touch:min-h-11 min-w-6 touch:min-w-11 items-center justify-center"
          >
            <input
              type="checkbox"
              checked={!!selected[r.id]}
              onchange={() => toggleScorer(r.id)}
              aria-label={`Select ${r.entry.label}`}
            />
          </label>
        {:else if col.id === 'scorer'}
          <span class="text-meta" title={r.id}>{r.entry.label}</span>
        {:else if col.id === 'counts'}
          <span class="text-fg-2">{formatCoverageCounts(r.entry)}</span>
        {:else if col.id === 'coverage'}
          <span class="text-fg-2">{formatCoveragePct(r.entry)}</span>
        {/if}
      {/snippet}
    </DataTable>
  {/if}

  <div class="flex flex-wrap items-center gap-2">
    <Button
      variant="primary"
      disabled={starting || job !== null || scorerIds.length === 0}
      disabledReason={scorerIds.length === 0
        ? 'There are no scores to compute.'
        : 'A computation is already running.'}
      onclick={openConfirmAll}
    >
      Compute all
    </Button>
    <Button
      disabled={starting || job !== null || selectedIds.length === 0}
      disabledReason={starting || job !== null
        ? 'A computation is already running.'
        : 'Tick at least one score first.'}
      onclick={openConfirmSelected}
    >
      Compute selected{selectedIds.length ? ` (${selectedIds.length})` : ''}
    </Button>
    {#if job}
      <span class="text-meta text-fg-2">
        Computing {job.scorers.map(nameOf).join(', ') || 'scores'}
        {job.total
          ? ` — ${job.processed.toLocaleString()} / ${job.total.toLocaleString()}`
          : '…'}
      </span>
      <button
        type="button"
        class="rounded border border-line-strong px-2 py-0.5 text-meta text-fg-2 hover:bg-surface-2"
        onclick={() => void cancelCompute()}
        disabled={cancelling}
      >
        {cancelling ? 'Cancelling…' : 'Cancel'}
      </button>
    {/if}
  </div>

  {#if computeError}
    <p
      class="rounded border border-danger/40 bg-danger/10 px-3 py-2 text-meta text-danger-text"
    >
      {computeError}
    </p>
  {/if}
</section>

{#if confirmScorers !== undefined}
  <Modal label="Confirm compute curation scores" onclose={closeConfirm}>
    <h3 class="mb-3 text-title font-semibold">Compute curation scores</h3>
    <p class="mb-3 text-body text-fg-2">
      {confirmScorers === null
        ? 'Runs every enabled scorer against the full pool.'
        : `Runs: ${confirmScorers?.map(nameOf).join(', ')}.`}
    </p>
    <p class="mb-3 text-meta text-fg-2">
      This is a deployment-wide, potentially long-running operation over the whole crop
      pool. Only one compute job can run at a time.
    </p>
    <div class="flex justify-end gap-2">
      <button type="button" class="btn" onclick={closeConfirm}>Cancel</button>
      <button type="button" class="btn btn-primary" onclick={() => void confirmCompute()}>
        Confirm
      </button>
    </div>
  </Modal>
{/if}
