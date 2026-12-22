<script lang="ts">
  /**
   * The jobs page: one row per served queue (counts by state, held or not), pause and resume,
   * clearing failed jobs after the served count is confirmed, the failed jobs with a retry (a
   * new job), and the stages that can run again for the photos that miss them. The queues are
   * read again while work is queued or running, and a job started here is followed to its end.
   * Counts, labels and the sentence about what a pause holds are served.
   */
  import { onMount } from 'svelte';
  import Modal from '$components/Modal.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import Badge from '$components/ui/Badge.svelte';
  import Button from '$components/ui/Button.svelte';
  import DataTable, { type Column } from '$components/ui/DataTable.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Section from '$components/ui/Section.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type {
    JobRefWire,
    QueueStage,
    QueueState,
    Queues,
  } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import {
    clearFailedJobs,
    getFailedJobs,
    getQueues,
    retryJob,
    runStage,
    setQueuePaused,
  } from '$lib/api_libraryRunning';
  import { formatCount } from '$lib/format/count';
  import { formatInstant } from '$lib/format/date';
  import { plural } from '$lib/format/plural';
  import { pollWhile } from '$lib/jobs/followJob';
  import type { JobView } from '$lib/types_jobs';
  import { toastStore } from '$stores/toast.svelte';
  import FollowedJob from './FollowedJob.svelte';
  import { gpuHoldLine } from './gpuHoldLine';
  import StageRunDialog from './StageRunDialog.svelte';

  let queues = $state<Queues | null>(null);
  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state<unknown>(null);
  let failedJobs = $state<JobView[]>([]);
  let failedError = $state<unknown>(null);
  let failedCursor = $state<string | null>(null);
  let failedMore = $state(false);
  let busyQueue = $state<string | null>(null);
  let busyRetry = $state<string | null>(null);
  let clearing = $state<QueueState | null>(null);
  let clearBusy = $state(false);
  let stageOpen = $state<QueueStage | null>(null);
  /** The jobs started here, followed where they were started. */
  let stageJobs = $state<Record<string, JobRefWire>>({});
  let retried = $state<JobRefWire[]>([]);
  /** Why the queues on screen are no longer being read again. */
  let stale = $state<unknown>(null);
  let watching: AbortController | null = null;
  const ctrl = new AbortController();

  const queueLabel = (queue: string): string =>
    queues?.queues.find((q) => q.queue === queue)?.label ?? 'Other work';
  const failedCount = (q: QueueState): number => q.counts['failed'] ?? 0;
  const failedTotal = (v: Queues): number =>
    v.queues.reduce((n, q) => n + failedCount(q), 0);
  const working = (v: Queues): boolean =>
    v.queues.some((q) => (q.counts['queued'] ?? 0) + (q.counts['running'] ?? 0) > 0);

  /** Reads the queues again, after the wait, until no job in them is queued or running. */
  async function watch(shown: Queues, signal: AbortSignal): Promise<void> {
    let inHand: Queues | null = shown;
    try {
      await pollWhile(
        async () => {
          const first = inHand;
          inHand = null;
          return first ?? getQueues(signal);
        },
        working,
        {
          intervalMs: 2000,
          maxIntervalMs: 5000,
          signal,
          onUpdate: (next) => {
            if (signal.aborted || !queues) return;
            const failedBefore = failedTotal(queues);
            queues = next;
            if (failedTotal(next) !== failedBefore) void loadFailed();
          },
        },
      );
    } catch (e) {
      if (!signal.aborted) stale = e;
    }
  }

  /** Puts a fresh answer on screen and starts the reads again from it. */
  function show(next: Queues): void {
    if (ctrl.signal.aborted) return;
    watching?.abort();
    watching = new AbortController();
    queues = next;
    stale = null;
    void watch(next, watching.signal);
  }

  async function loadQueues(): Promise<void> {
    try {
      show(await getQueues(ctrl.signal));
      status = 'ready';
    } catch (e) {
      if (ctrl.signal.aborted) return;
      if (queues) {
        stale = e;
        return;
      }
      error = e;
      status = 'failed';
    }
  }

  function jobEnded(): void {
    void loadQueues();
    void loadFailed();
  }

  async function loadFailed(more = false): Promise<void> {
    failedMore = more;
    try {
      const page = await getFailedJobs(more ? failedCursor : null, ctrl.signal);
      failedJobs = more ? [...failedJobs, ...page.items] : page.items;
      failedCursor = page.next_cursor ?? null;
      failedError = null;
    } catch (e) {
      if (ctrl.signal.aborted) return;
      failedError = e;
    } finally {
      failedMore = false;
    }
  }

  async function setPaused(q: QueueState, paused: boolean): Promise<void> {
    if (busyQueue) return;
    busyQueue = q.queue;
    try {
      show(await setQueuePaused(q.queue, paused));
      toastStore.push({
        kind: 'success',
        text: paused ? `${q.label} paused for every library` : `${q.label} resumed`,
        ttl_ms: 8000,
        ...(paused
          ? { action: { label: 'Undo', run: () => void setPaused(q, false) } }
          : {}),
      });
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      busyQueue = null;
    }
  }

  async function clearFailed(): Promise<void> {
    if (!clearing || clearBusy) return;
    const q = clearing;
    clearBusy = true;
    try {
      show(await clearFailedJobs(q.queue, failedCount(q)));
      toastStore.success(
        `${plural(failedCount(q), 'failed job')} cleared from ${q.label}`,
      );
      clearing = null;
      await loadFailed();
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      clearBusy = false;
    }
  }

  async function retry(job: JobView): Promise<void> {
    if (busyRetry) return;
    busyRetry = job.id;
    try {
      const started = await retryJob(job.id);
      retried = [started, ...retried];
      toastStore.success(`${started.label} started again`);
      await Promise.all([loadQueues(), loadFailed()]);
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      busyRetry = null;
    }
  }

  async function runStageNow(stage: QueueStage): Promise<void> {
    const started = await runStage(stage.stage);
    stageJobs[stage.stage] = started;
    toastStore.success(`${started.label} started`);
    await loadQueues();
  }

  const columns: Column<QueueState>[] = [
    { id: 'queue', label: 'Work' },
    { id: 'state', label: 'State' },
    { id: 'jobs', label: 'Jobs' },
    { id: 'acts', label: 'Actions', acts: true },
  ];

  onMount(() => {
    void loadQueues();
    void loadFailed();
    return () => {
      ctrl.abort();
      watching?.abort();
    };
  });
</script>

<PageShell width="full" data-testid="jobs-page">
  <PageHeader
    title="Jobs"
    description={queues?.sentence}
    describing={status === 'loading'}
  />

  {#if status === 'loading'}
    <div data-testid="jobs-loading"><Skeleton lines={5} /></div>
  {:else if status === 'failed'}
    <ErrorState
      title="The queues did not load"
      {error}
      onretry={() => {
        status = 'loading';
        void loadQueues();
      }}
    />
  {:else if queues}
    {#if stale}
      <div
        class="mb-4 flex flex-wrap items-center gap-x-4 gap-y-2"
        data-testid="queues-stale"
      >
        <p class="text-body text-danger-text" role="alert">
          These queues are not being read again: {apiErrorText(stale)}
        </p>
        <Button size="sm" icon="refresh-cw" onclick={() => void loadQueues()}>
          Read again
        </Button>
      </div>
    {/if}
    {#if queues.video_backlog}
      <Section title="Video analysis">
        <p class="text-body text-fg-2 tabular-nums" data-testid="video-backlog">
          {queues.video_backlog.words}
        </p>
      </Section>
    {/if}
    {#if queues.queues.length === 0}
      <EmptyState icon="jobs" title="No work queues" description={queues.sentence} />
    {:else}
      <Section title="Queues">
        <DataTable
          {columns}
          rows={queues.queues}
          rowKey={(q) => q.queue}
          rowTestId={() => 'queue-row'}
          label="Work queues"
        >
          {#snippet cell(q, col)}
            {#if col.id === 'queue'}
              <span class="text-fg-1">{q.label}</span>
            {:else if col.id === 'state'}
              {#if q.paused}<Badge tone="warn">Paused</Badge>{:else}<Badge tone="success">
                  Active
                </Badge>{/if}
              {#if q.gpu_hold}
                <p
                  class="mt-1 text-meta text-fg-3"
                  data-testid="queue-gpu-hold-{q.queue}"
                >
                  {gpuHoldLine(q.gpu_hold)}
                </p>
              {/if}
            {:else if col.id === 'jobs'}
              <span class="flex flex-wrap gap-x-4 gap-y-1 text-body tabular-nums">
                {#each Object.entries(q.counts) as [name, n] (name)}
                  <span class="text-fg-2">
                    {queues?.count_labels[name] ?? name}
                    {formatCount(n)}
                  </span>
                {/each}
              </span>
            {:else}
              <span class="flex flex-wrap gap-2">
                {#if q.paused}
                  <Button
                    size="sm"
                    icon="play"
                    loading={busyQueue === q.queue}
                    aria-label="Resume {q.label}"
                    data-testid="queue-resume-{q.queue}"
                    onclick={() => void setPaused(q, false)}
                  >
                    Resume
                  </Button>
                {:else}
                  <Button
                    size="sm"
                    icon="pause"
                    loading={busyQueue === q.queue}
                    aria-label="Pause {q.label}"
                    data-testid="queue-pause-{q.queue}"
                    onclick={() => void setPaused(q, true)}
                  >
                    Pause
                  </Button>
                {/if}
                {#if failedCount(q) > 0}
                  <Button
                    size="sm"
                    icon="trash"
                    data-testid="queue-clear-{q.queue}"
                    onclick={() => (clearing = q)}
                  >
                    Clear failed
                  </Button>
                {/if}
              </span>
            {/if}
          {/snippet}
        </DataTable>
      </Section>
    {/if}

    {#if queues.stages.length > 0}
      <Section title="Run a stage again">
        <ul class="divide-y divide-line rounded-card border border-line">
          {#each queues.stages as s (s.stage)}
            <li
              class="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 p-3"
              data-testid="stage-row"
            >
              <div class="min-w-0">
                <p class="text-body text-fg-1">{s.label}</p>
                <p class="text-meta text-fg-3 tabular-nums">
                  {plural(s.n_missing, 'photo')} miss it
                </p>
                <p class="text-meta text-fg-3">
                  Run again does this work for the photos that miss it.
                </p>
                {#if stageJobs[s.stage]}
                  {@const run = stageJobs[s.stage]!}
                  {#key run.id}
                    <FollowedJob jobId={run.id} label={run.label} onended={jobEnded} />
                  {/key}
                {/if}
              </div>
              <Button
                size="sm"
                icon="refresh-cw"
                data-testid="stage-run-{s.stage}"
                onclick={() => (stageOpen = s)}
              >
                Run again
              </Button>
            </li>
          {/each}
        </ul>
      </Section>
    {/if}

    <Section title="Failed jobs">
      {#if retried.length > 0}
        <ul class="mb-3 flex flex-col gap-1">
          {#each retried as run (run.id)}
            <li>
              <FollowedJob jobId={run.id} label={run.label} onended={jobEnded} />
            </li>
          {/each}
        </ul>
      {/if}
      {#if failedError}
        <ErrorState
          title="The failed jobs did not load"
          error={failedError}
          onretry={() => void loadFailed()}
        />
      {:else if failedJobs.length === 0}
        <p class="text-body text-fg-2" data-testid="failed-none">No job has failed.</p>
      {:else}
        <ul class="divide-y divide-line rounded-card border border-line">
          {#each failedJobs as job (job.id)}
            <li
              class="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 p-3"
              data-testid="failed-job"
              title={job.kind}
            >
              <div class="min-w-0 flex-1">
                <p class="text-body text-fg-1">
                  {job.error_message ?? 'The job failed without a message.'}
                </p>
                <p class="text-meta text-fg-3">
                  {queueLabel(job.queue)}, {formatInstant(
                    job.finished_at ?? job.created_at,
                  )}
                </p>
              </div>
              <Button
                size="sm"
                icon="rotate-ccw"
                loading={busyRetry === job.id}
                data-testid="failed-retry"
                onclick={() => void retry(job)}
              >
                Retry
              </Button>
            </li>
          {/each}
        </ul>
        {#if failedCursor}
          <InfiniteFooter
            compact
            shown={failedJobs.length}
            total={0}
            capped={false}
            unknown
            noun="failed jobs"
            loading={failedMore}
            testid="failed-more"
            onmore={() => loadFailed(true)}
          />
        {/if}
      {/if}
    </Section>
  {/if}
</PageShell>

{#if stageOpen}
  {@const stage = stageOpen}
  <StageRunDialog
    {stage}
    onrun={() => runStageNow(stage)}
    onclose={() => (stageOpen = null)}
  />
{/if}

{#if clearing}
  <Modal
    label="Clear failed jobs"
    onclose={clearBusy ? undefined : () => (clearing = null)}
    data-testid="clear-dialog"
  >
    <h2 class="mb-2 text-title font-semibold text-fg-1">Clear failed jobs</h2>
    <p class="mb-3 text-body text-fg-2">
      This removes {plural(failedCount(clearing), 'failed job')} of {clearing.label} from this
      library's list. It cannot be undone. Jobs can be retried from the list until then.
    </p>
    <div class="flex justify-end gap-2">
      <Button onclick={() => (clearing = null)} disabled={clearBusy}>Cancel</Button>
      <Button
        variant="danger"
        loading={clearBusy}
        data-testid="clear-confirm"
        onclick={() => void clearFailed()}
      >
        Clear failed
      </Button>
    </div>
  </Modal>
{/if}
