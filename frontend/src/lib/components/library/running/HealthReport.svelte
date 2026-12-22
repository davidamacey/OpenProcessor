<script lang="ts">
  /**
   * The health report: what the nightly check found, grouped by kind. The sentences, the counts
   * and the last run's facts are served; the check only reports, so the acts here are "Run now",
   * followed to its end before the report is read again, hiding a finding (with Undo) and "Show
   * all", which adds the hidden and the fixed ones.
   */
  import { onMount } from 'svelte';
  import Badge from '$components/ui/Badge.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Section from '$components/ui/Section.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type {
    HealthFinding,
    HealthReport,
    JobRefWire,
  } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import {
    getHealthReport,
    runHealthCheck,
    setFindingDismissed,
  } from '$lib/api_libraryRunning';
  import { formatCount } from '$lib/format/count';
  import { formatInstant } from '$lib/format/date';
  import { JOB_DONE_STATUSES, type JobView } from '$lib/types_jobs';
  import { toastStore } from '$stores/toast.svelte';
  import FollowedJob from './FollowedJob.svelte';

  let report = $state<HealthReport | null>(null);
  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state<unknown>(null);
  let showAll = $state(false);
  let running = $state(false);
  let check = $state<JobRefWire | null>(null);
  let checking = $state(false);
  let moreBusy = $state(false);
  /** The last page read failed; shown at the foot of the list with a Retry. */
  let moreError = $state<unknown>(null);
  let busyFinding = $state<string | null>(null);
  let ctrl = new AbortController();

  async function load(quiet = false): Promise<void> {
    ctrl.abort();
    ctrl = new AbortController();
    const signal = ctrl.signal;
    if (!quiet) status = 'loading';
    try {
      report = await getHealthReport({ closed: showAll, cursor: null }, signal);
      status = 'ready';
    } catch (e) {
      if (signal.aborted) return;
      error = e;
      status = 'failed';
    }
  }

  async function more(): Promise<void> {
    if (!report?.next_cursor || moreBusy) return;
    moreBusy = true;
    moreError = null;
    try {
      const next = await getHealthReport(
        { closed: showAll, cursor: report.next_cursor },
        ctrl.signal,
      );
      report = { ...next, findings: [...report.findings, ...next.findings] };
    } catch (e) {
      if (!ctrl.signal.aborted) moreError = e;
    } finally {
      moreBusy = false;
    }
  }

  async function runNow(): Promise<void> {
    if (running) return;
    running = true;
    try {
      check = await runHealthCheck();
      toastStore.success(`${check.label} started`);
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      running = false;
    }
  }

  function checkEnded(job: JobView): void {
    if (JOB_DONE_STATUSES.includes(job.status)) void load(true);
  }

  async function dismiss(f: HealthFinding, dismissed: boolean): Promise<void> {
    if (busyFinding) return;
    busyFinding = f.finding_id;
    try {
      await setFindingDismissed(f.finding_id, dismissed);
      toastStore.push({
        kind: 'success',
        text: dismissed ? 'Finding dismissed' : 'Finding shown again',
        ttl_ms: 8000,
        ...(dismissed
          ? { action: { label: 'Undo', run: () => void dismiss(f, false) } }
          : {}),
      });
      await load(true);
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      busyFinding = null;
    }
  }

  function toggleAll(): void {
    showAll = !showAll;
    void load();
  }

  const groups = $derived.by(() => {
    const by: Record<string, { title: string; findings: HealthFinding[] }> = {};
    for (const f of report?.findings ?? []) {
      (by[f.kind] ??= { title: f.kind_label, findings: [] }).findings.push(f);
    }
    return Object.entries(by);
  });

  onMount(() => {
    void load();
    return () => ctrl.abort();
  });
</script>

<PageShell width="full" data-testid="health-report">
  <PageHeader
    title="Health"
    description={report?.sentence}
    describing={status === 'loading'}
  >
    {#snippet actions()}
      <label class="flex items-center gap-2 text-body text-fg-2 touch:min-h-11">
        <input
          type="checkbox"
          data-testid="health-show-all"
          checked={showAll}
          onclick={toggleAll}
        />
        Show dismissed and fixed
      </label>
      <Button
        variant="primary"
        icon="refresh-cw"
        loading={running || checking}
        data-testid="health-run"
        onclick={() => void runNow()}
      >
        Run now
      </Button>
    {/snippet}
  </PageHeader>

  {#if check}
    <div class="mb-4">
      {#key check}
        <FollowedJob
          jobId={check.id}
          label={check.label}
          bind:busy={checking}
          onended={checkEnded}
        />
      {/key}
    </div>
  {/if}

  {#if status === 'loading'}
    <div data-testid="health-loading"><Skeleton lines={6} /></div>
  {:else if status === 'failed'}
    <ErrorState
      title="The health report did not load"
      {error}
      onretry={() => void load()}
    />
  {:else if report}
    <dl class="mb-6 flex flex-wrap gap-x-8 gap-y-2 text-body" data-testid="health-facts">
      <div>
        <dt class="text-meta text-fg-3">Last run</dt>
        <dd class="text-fg-1" data-testid="health-last-run">
          {report.last_run_at ? formatInstant(report.last_run_at) : 'Not run yet'}
        </dd>
      </div>
      <div>
        <dt class="text-meta text-fg-3">Share of photos checked in the last 30 days</dt>
        <dd class="text-fg-1 tabular-nums">
          {Math.round(report.checked_share_30d * 100)}%
        </dd>
      </div>
      {#if report.stopped_at_limit}
        <div data-testid="health-stopped">
          <dt class="text-meta text-fg-3">Last run</dt>
          <dd><Badge tone="warn">Stopped at its time limit</Badge></dd>
        </div>
      {/if}
    </dl>

    {#if report.findings.length === 0}
      <EmptyState
        icon="health"
        title={!report.last_run_at
          ? 'Not checked yet'
          : showAll
            ? 'Nothing found, dismissed or fixed'
            : 'Nothing needs attention'}
      />
    {:else}
      {#each groups as [kind, group] (kind)}
        <div data-testid="finding-group">
          <Section title={group.title}>
            <ul class="divide-y divide-line rounded-card border border-line">
              {#each group.findings as f (f.finding_id)}
                <li
                  class="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 p-3"
                  data-testid="finding"
                >
                  <div class="min-w-0 flex-1">
                    <p class="text-body text-fg-1">{f.sentence}</p>
                    {#if f.path}
                      <p class="truncate text-meta text-fg-2" title={f.path}>{f.path}</p>
                    {/if}
                    <p class="text-meta text-fg-3">Found {formatInstant(f.found_at)}</p>
                  </div>
                  {#if f.state === 'open'}
                    <Button
                      size="sm"
                      loading={busyFinding === f.finding_id}
                      data-testid="finding-dismiss"
                      onclick={() => void dismiss(f, true)}
                    >
                      Dismiss
                    </Button>
                  {:else if f.state === 'dismissed'}
                    <Badge>Dismissed</Badge>
                    <Button
                      size="sm"
                      loading={busyFinding === f.finding_id}
                      data-testid="finding-show-again"
                      onclick={() => void dismiss(f, false)}
                    >
                      Show again
                    </Button>
                  {:else}
                    <Badge tone="success">Fixed</Badge>
                  {/if}
                </li>
              {/each}
            </ul>
          </Section>
        </div>
      {/each}
      <p class="text-meta text-fg-3 tabular-nums">
        {formatCount(report.findings.length)} of {formatCount(
          report.total,
        )}{report.total_capped ? '+' : ''} shown
      </p>
      {#if report.next_cursor}
        <InfiniteFooter
          compact
          shown={report.findings.length}
          total={report.total}
          capped={report.total_capped}
          unknown={false}
          noun="findings"
          loading={moreBusy}
          error={moreError}
          testid="health-more"
          onmore={() => more()}
        />
      {/if}
    {/if}
  {/if}
</PageShell>
