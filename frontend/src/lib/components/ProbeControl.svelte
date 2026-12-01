<script lang="ts">
  import { jobPhase } from '$lib/jobs/jobPhase';
  import { apiErrorText } from '$lib/api_errors';
  /**
   * "Run probe predictions" control — `/train`, embedded in `RunResults`
   * for a finished run (OpenProcessor #36 item 8). Populates
   * `probe_pred_*` on items, which is the one prerequisite `/review`'s
   * Uncertainty and Model-disagreements queues need (see item 9's
   * `empty_state.has_probe_predictions`).
   *
   * Follows `ScoresCard.svelte`'s job-poll pattern: idempotent
   * confirm-before-start, adopt-in-flight-on-mount, explicit Cancel,
   * served result/error rendered verbatim — never reworded or
   * recomputed. `POST {API_PREFIX}/probe/run` 409s when this run isn't
   * finished, has no exported checkpoint, or a probe is already running
   * (possibly from a DIFFERENT run — `canRunProbe` only guards the
   * obviously-unqualifying cases client-side; the 409 detail is shown
   * as-is for anything else).
   */
  import {
    cancelProbe,
    getProbeStatus,
    runProbe,
    type ProbeStatusResponse,
  } from '$lib/api_train';
  import { canRunProbe, classifyProbePoll, FIND_DISAGREEMENTS } from '$lib/probe';
  import { toastStore } from '$stores/toast.svelte';
  import type { TrainJobStatus } from '$lib/types_train';
  import Modal from '$components/Modal.svelte';

  const JOB_POLL_MS = 3000;

  interface Props {
    status: TrainJobStatus;
  }

  let { status }: Props = $props();

  let job = $state<ProbeStatusResponse | null>(null);
  let starting = $state(false);
  let cancelling = $state(false);
  let confirmOpen = $state(false);
  let jobPoll: ReturnType<typeof setInterval> | null = null;
  /** The most recently finished/failed/cancelled result FOR THIS RUN,
   *  kept visible after the job clears so "Failed: <server message>"
   *  doesn't vanish the instant polling stops. Cleared on a fresh start. */
  let lastResult = $state<ProbeStatusResponse | null>(null);

  const eligible = $derived(canRunProbe(status));
  // A probe job started for a DIFFERENT run's job_id still shows as
  // "running" here — GET /probe/status is a single current/last-job
  // singleton, not scoped per train run — so the button disables and
  // says which run owns it, rather than silently offering a click that
  // will 409.
  const runningElsewhere = $derived(
    job !== null && job.train_job_id != null && job.train_job_id !== status.job_id,
  );
  const runningHere = $derived(
    job !== null && (job.train_job_id == null || job.train_job_id === status.job_id),
  );

  function stopJobPoll(): void {
    if (jobPoll) clearInterval(jobPoll);
    jobPoll = null;
  }

  // See ScoresCard: `destroyed` stops an adopt read that resolves after
  // unmount (or after `eligible` flipped) from starting an orphan poll;
  // `polling` stops a slow read from overlapping the next tick.
  let destroyed = false;
  let polling = false;

  async function pollJob(): Promise<void> {
    if (polling) return;
    polling = true;
    let st: ProbeStatusResponse;
    try {
      st = await getProbeStatus();
    } catch {
      return; // transient — keep polling
    } finally {
      polling = false;
    }
    if (destroyed || jobPoll === null) return;
    const outcome = classifyProbePoll(st.status);
    if (outcome === 'running') {
      job = st;
      return;
    }
    job = null;
    stopJobPoll();
    if (st.train_job_id === status.job_id || st.job_id === status.job_id) {
      lastResult = st;
    }
    if (outcome === 'completed') {
      toastStore.success(
        st.updated_count != null
          ? `Probe finished — ${st.updated_count.toLocaleString()} items updated.`
          : 'Probe finished.',
      );
    } else if (outcome === 'failed') {
      toastStore.error(`Probe failed: ${st.error ?? 'unknown error'}`);
    }
    // 'cancelled' — no toast, the operator asked for this.
  }

  function startJobPoll(): void {
    stopJobPoll();
    if (destroyed) return;
    jobPoll = setInterval(() => void pollJob(), JOB_POLL_MS);
  }

  /** Adopt a probe job already running (another tab, or before a
   *  reload) — checked once per mount, same shape as ScoresCard's
   *  adoptInFlightJob. */
  async function adoptInFlightJob(): Promise<void> {
    try {
      const st = await getProbeStatus();
      if (jobPhase(st.status) === 'active') {
        job = st;
        startJobPoll();
      }
    } catch {
      // No status endpoint / transient failure — nothing to adopt.
    }
  }

  $effect(() => {
    // Only poll for an in-flight job when this run could plausibly have
    // started one — a run RunResults renders for that never qualifies
    // (no checkpoint, not finished) has nothing of its own to adopt, and
    // the component itself renders nothing in that case, so firing a
    // GET here would be a probe-status request on every unrelated past
    // run's Results panel for no visible effect.
    destroyed = false;
    if (eligible) void adoptInFlightJob();
    return () => {
      destroyed = true;
      stopJobPoll();
    };
  });

  function openConfirm(): void {
    confirmOpen = true;
  }

  function closeConfirm(): void {
    confirmOpen = false;
  }

  async function confirmRun(): Promise<void> {
    if (starting || job) return;
    confirmOpen = false;
    starting = true;
    lastResult = null;
    try {
      job = await runProbe(status.job_id);
      startJobPoll();
      toastStore.info('Probe started…');
    } catch (e) {
      const detail = apiErrorText(e);
      lastResult = { status: 'failed', error: String(detail) };
      toastStore.error(`Probe failed to start: ${detail}`);
    } finally {
      starting = false;
    }
  }

  async function cancelRun(): Promise<void> {
    if (cancelling) return;
    cancelling = true;
    try {
      await cancelProbe();
      toastStore.info('Probe cancelled.');
    } catch (e) {
      toastStore.error(`Cancel failed: ${apiErrorText(e)}`);
    } finally {
      job = null;
      stopJobPoll();
      cancelling = false;
    }
  }
</script>

{#if eligible || runningHere || lastResult}
  <div class="flex flex-wrap items-center gap-2 text-meta" data-testid="probe-control">
    <span
      class="font-semibold text-fg-2"
      title="Runs this model over the items so Disagreements lists where it differs from your labels"
    >
      New model
    </span>
    {#if runningHere}
      <span class="text-fg-2">
        {job?.status === 'running' ? 'Running…' : job?.status}
      </span>
      <button
        type="button"
        class="min-h-6 touch:min-h-11 rounded border border-line-strong px-2 py-0.5 text-fg-2 hover:bg-surface-2"
        onclick={() => void cancelRun()}
        disabled={cancelling}
      >
        {cancelling ? 'Cancelling…' : 'Cancel'}
      </button>
    {:else if runningElsewhere}
      <span class="text-fg-3" title={job?.train_job_id ?? undefined}>
        A probe is already running for another run.
      </span>
    {:else}
      <button
        type="button"
        class="min-h-6 touch:min-h-11 rounded border border-line-strong bg-surface-0 px-2 py-0.5 text-accent-text hover:border-accent hover:bg-accent/10"
        onclick={openConfirm}
        disabled={starting || !eligible}
        title={eligible
          ? undefined
          : 'This run has no exported checkpoint to probe from.'}
      >
        {starting ? 'Starting…' : FIND_DISAGREEMENTS}
      </button>
    {/if}
    {#if lastResult && !runningHere}
      {#if lastResult.status === 'failed'}
        <span class="text-danger-text">
          Failed: {lastResult.error ?? 'unknown error'}
        </span>
      {:else if lastResult.status === 'cancelled'}
        <span class="text-fg-3">Cancelled.</span>
      {:else}
        <span class="text-success-text">
          Done{lastResult.updated_count != null
            ? ` — ${lastResult.updated_count.toLocaleString()} items updated`
            : ''}.
        </span>
      {/if}
    {/if}
  </div>
{/if}

{#if confirmOpen}
  <Modal label="Confirm find disagreements" onclose={closeConfirm} layer="top">
    <h3 class="mb-3 text-title font-semibold">{FIND_DISAGREEMENTS}</h3>
    <p class="mb-3 text-body text-fg-2">
      Runs this run's exported checkpoint over the crop pool to populate
      <code>probe_pred_*</code>. This is what the Uncertainty and Model-disagreements
      review queues need — they stay empty until a probe has run at least once.
    </p>
    <p class="mb-3 text-meta text-fg-2">
      Deployment-wide, potentially long-running. Only one probe job can run at a time.
    </p>
    <div class="flex justify-end gap-2">
      <button type="button" class="btn" onclick={closeConfirm}>Cancel</button>
      <button type="button" class="btn btn-primary" onclick={() => void confirmRun()}>
        Confirm
      </button>
    </div>
  </Modal>
{/if}
