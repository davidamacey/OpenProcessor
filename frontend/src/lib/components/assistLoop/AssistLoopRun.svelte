<script lang="ts">
  /**
   * A loop in flight or finished: its status and why it stopped, the budget
   * pools against their caps, per-level counts, the totals, the audit result and
   * the controls the server offers (`control`: pause, resume, cancel, edit the
   * budget). Every figure and every enabled button is the server's.
   */
  import type { AssistLoopController } from '$lib/assistLoop/assistLoopController.svelte';
  import AssistLoopBudgetEdit from '$components/assistLoop/AssistLoopBudgetEdit.svelte';
  import AssistLoopMetrics from '$components/assistLoop/AssistLoopMetrics.svelte';
  import AssistLoopReview from '$components/assistLoop/AssistLoopReview.svelte';
  import { formatCount } from '$lib/format/count';
  import { formatDuration } from '$lib/format/duration';
  import { formatInstant } from '$lib/format/date';
  import type { LoopPoolBudget } from '$lib/types_assistLoop';

  interface Props {
    ctl: AssistLoopController;
  }

  let { ctl }: Props = $props();

  const loop = $derived(ctl.loop);
  const control = $derived(ctl.control);
  let editingBudget = $state(false);
  let reviewing = $state(false);

  const STATUS_TEXT: Record<string, string> = {
    queued: 'Queued for the worker',
    running: 'Running',
    paused: 'Paused',
    cancelling: 'Canceling (the requests in flight finish first)',
    completed: 'Completed',
    completed_with_errors: 'Completed with errors',
    cancelled: 'Canceled',
    failed: 'Failed',
    interrupted: 'Interrupted (the worker stopped); resume to continue',
  };
  const STOP_TEXT: Record<string, string> = {
    done: 'every cluster was decided',
    budget_crops:
      'the crop budget was spent; clusters it could not cover were left not visited',
    budget_requests: 'the request budget was spent',
    budget_time: 'the time budget ran out',
    vlm_failed: 'the VLM did not answer; fix the endpoint or model, then resume',
  };
  const PAUSE_TEXT: Record<string, string> = {
    user: 'paused by a person',
    audit: 'the second opinion disagreed with too many labels',
    budget: 'a budget limit was reached; raise it, then resume',
    project_paused: 'the project is paused',
    vlm_unavailable: 'the VLM endpoint did not answer',
  };
  const BLOCKED_TEXT: Record<string, string> = {
    project_paused: 'Resume the project first.',
    vlm_unavailable: 'The VLM endpoint is not available; fix it, then resume.',
  };

  function pct(spent: number, max: number): number {
    return max > 0 ? Math.min(100, (spent / max) * 100) : 0;
  }
</script>

{#snippet pool(name: string, b: LoopPoolBudget)}
  <div class="flex flex-col gap-1" data-testid="loop-pool-{name.toLowerCase()}">
    <div class="flex justify-between gap-2">
      <span class="text-fg-2">{name} crops</span>
      <span class="text-fg-1 tabular-nums">
        {formatCount(b.crops_spent)} / {formatCount(b.max_crops)}
      </span>
    </div>
    <div
      class="h-1.5 rounded bg-surface-2"
      role="progressbar"
      aria-label="{name} crops spent"
      aria-valuemin="0"
      aria-valuemax={b.max_crops}
      aria-valuenow={b.crops_spent}
    >
      <div
        class="h-1.5 rounded bg-info/70"
        style="width: {pct(b.crops_spent, b.max_crops)}%"
      ></div>
    </div>
    <div class="flex justify-between gap-2 text-fg-3">
      <span>{formatCount(b.crops_reserved)} in flight</span>
      <span>
        {formatCount(b.requests_spent)} / {formatCount(b.max_requests)} requests
      </span>
    </div>
  </div>
{/snippet}

{#if loop}
  {#if editingBudget}
    <AssistLoopBudgetEdit {ctl} onclose={() => (editingBudget = false)} />
  {/if}
  <div
    class="flex flex-col gap-4 text-meta"
    data-testid="loop-run"
    data-status={loop.status}
  >
    <div class="flex flex-wrap items-center gap-3">
      <p class="text-body text-fg-1" role="status" data-testid="loop-status">
        {STATUS_TEXT[loop.status] ?? loop.status}
        {#if loop.status === 'paused' && loop.pause_reason}
          <span class="text-fg-2">
            : {PAUSE_TEXT[loop.pause_reason] ?? loop.pause_reason}
          </span>
        {:else if loop.stop_reason}
          <span class="text-fg-2">
            : {STOP_TEXT[loop.stop_reason] ?? loop.stop_reason}
          </span>
        {/if}
      </p>
      <span class="text-fg-3 tabular-nums" title={loop.created_at ?? ''}>
        <code>{loop.loop_id}</code> · {formatInstant(loop.started_at ?? loop.created_at)}
      </span>
      {#if control}
        <div class="ml-auto flex flex-wrap items-center gap-2">
          {#if control.state === 'pausing'}
            <span class="text-fg-2" data-testid="loop-pausing">
              Pausing at the next cluster
            </span>
          {/if}
          {#if control.can_pause}
            <button
              type="button"
              class="btn btn-sm"
              disabled={ctl.busy}
              onclick={() => void ctl.pause()}
              data-testid="loop-pause"
            >
              Pause the loop
            </button>
          {/if}
          {#if control.can_edit_budget}
            <button
              type="button"
              class="btn btn-sm"
              disabled={ctl.busy}
              onclick={() => (editingBudget = true)}
              data-testid="loop-budget-edit"
            >
              Edit the budget
            </button>
          {/if}
          {#if control.can_cancel}
            <button
              type="button"
              class="btn btn-sm"
              disabled={ctl.busy}
              onclick={() => void ctl.cancel()}
              data-testid="loop-cancel"
            >
              Cancel the loop
            </button>
          {/if}
          {#if control.can_resume}
            <button
              type="button"
              class="btn btn-sm btn-primary"
              disabled={ctl.busy}
              onclick={() => void ctl.resume()}
              data-testid="loop-resume"
            >
              Resume the loop
            </button>
          {:else if control.resume_blocked_reason}
            <span class="text-warn-text" data-testid="loop-resume-blocked">
              {BLOCKED_TEXT[control.resume_blocked_reason] ??
                control.resume_blocked_reason}
            </span>
          {/if}
        </div>
      {/if}
    </div>

    {#if loop.error}
      <p class="text-danger-text" data-testid="loop-error">{loop.error}</p>
    {/if}
    {#if ctl.actionError}
      <p class="text-danger-text" role="alert" data-testid="loop-action-error">
        {ctl.actionError}
      </p>
    {/if}

    {#if loop.budget}
      <div class="grid grid-cols-1 gap-4 sm:grid-cols-3" data-testid="loop-budget-view">
        {@render pool('VLM', loop.budget.vlm)}
        {#if loop.budget.audit}
          {@render pool('Audit', loop.budget.audit)}
        {/if}
        <div class="flex flex-col gap-1">
          <span class="text-fg-2">Time</span>
          <span class="text-fg-1 tabular-nums" data-testid="loop-wall">
            {formatDuration(loop.budget.wall_s)} used
          </span>
        </div>
      </div>
    {/if}

    {#if loop.totals}
      <dl
        class="grid grid-cols-2 gap-x-6 gap-y-2 sm:grid-cols-4"
        data-testid="loop-totals"
      >
        <div>
          <dt class="text-fg-3">Labels propagated</dt>
          <dd class="text-title text-fg-1 tabular-nums" data-testid="loop-propagated">
            {formatCount(loop.totals.items_propagated)}
          </dd>
        </div>
        <div>
          <dt class="text-fg-3">Labeled by the VLM directly</dt>
          <dd class="text-title text-fg-1 tabular-nums">
            {formatCount(loop.totals.items_direct)}
          </dd>
        </div>
        <div>
          <dt class="text-fg-3">Clusters left for review</dt>
          <dd class="text-title text-fg-1 tabular-nums">
            {formatCount(loop.totals.clusters_left_for_review)}
          </dd>
        </div>
        <div>
          <dt class="text-fg-3">Items left for review</dt>
          <dd class="text-title text-fg-1 tabular-nums">
            {formatCount(loop.totals.items_left_for_review)}
          </dd>
        </div>
      </dl>
      {#if Object.values(loop.totals.skipped).some((n) => n > 0)}
        <p class="text-fg-3" data-testid="loop-skipped">
          Skipped:
          {Object.entries(loop.totals.skipped)
            .filter(([, n]) => n > 0)
            .map(([k, n]) => `${formatCount(n)} ${k.replace('_', ' ')}`)
            .join(', ')}.
        </p>
      {/if}
    {/if}

    {#if loop.loop_id}
      <div class="flex flex-col gap-3" data-testid="loop-review-block">
        <div class="flex flex-wrap items-center gap-3">
          <h3 class="text-body font-medium text-fg-1">Review and metrics</h3>
          {#if !reviewing}
            <button
              type="button"
              class="btn btn-sm"
              data-testid="loop-review-open"
              onclick={() => (reviewing = true)}
            >
              Review the labels
              {#if ctl.reviewPending}
                <span class="tabular-nums" data-testid="loop-review-pending">
                  ({formatCount(ctl.reviewPending.verify)} to verify,
                  {formatCount(ctl.reviewPending.blind_audit)} in the blind audit)
                </span>
              {/if}
            </button>
          {/if}
        </div>
        {#if reviewing}
          <AssistLoopReview
            {ctl}
            loopId={loop.loop_id}
            onclose={() => (reviewing = false)}
          />
        {/if}
        {#if ctl.metrics}
          <AssistLoopMetrics metrics={ctl.metrics} />
        {:else if ctl.metricsError}
          <p class="text-danger-text" role="alert" data-testid="loop-metrics-error">
            {ctl.metricsError}
          </p>
        {/if}
      </div>
    {/if}

    {#if loop.levels.length > 0}
      <table class="w-full text-left" data-testid="loop-levels">
        <caption class="mb-1 text-left text-body font-medium text-fg-1">
          Progress by level
        </caption>
        <thead class="text-fg-3">
          <tr>
            <th scope="col" class="pr-3 font-normal">Level</th>
            <th scope="col" class="pr-3 font-normal">Clusters</th>
            <th scope="col" class="pr-3 font-normal">Passed</th>
            <th scope="col" class="pr-3 font-normal">Split</th>
            <th scope="col" class="pr-3 font-normal">For review</th>
            <th scope="col" class="pr-3 font-normal">Stale</th>
            <th scope="col" class="pr-3 font-normal">Not visited</th>
            <th scope="col" class="pr-3 font-normal">Labels propagated</th>
            <th scope="col" class="font-normal">Crops spent</th>
          </tr>
        </thead>
        <tbody class="text-fg-1 tabular-nums">
          {#each loop.levels as l (l.level)}
            <tr>
              <th scope="row" class="pr-3 text-left font-normal">{l.level}</th>
              <td class="pr-3">{formatCount(l.nodes)}</td>
              <td class="pr-3">{formatCount(l.passed)}</td>
              <td class="pr-3">{formatCount(l.split)}</td>
              <td class="pr-3">{formatCount(l.review_leaf + l.review_small)}</td>
              <td class="pr-3">{formatCount(l.stale)}</td>
              <td class="pr-3">{formatCount(l.unvisited)}</td>
              <td class="pr-3">{formatCount(l.items_propagated)}</td>
              <td>{formatCount(l.crops_spent)}</td>
            </tr>
          {/each}
        </tbody>
      </table>
    {/if}

    {#if loop.audit}
      <div data-testid="loop-audit" data-audit-status={loop.audit.status}>
        <h3 class="mb-1 text-body font-medium text-fg-1">Second opinion</h3>
        {#if loop.audit.status === 'off'}
          <p class="text-fg-2">
            Off: no second model re-checked the labels this loop propagated.
          </p>
        {:else}
          <p class="text-fg-2">
            <span data-testid="loop-audit-status">
              {loop.audit.status.replace('_', ' ')}
            </span>:
            {formatCount(loop.audit.agreed)} of {formatCount(loop.audit.sampled)} sampled labels
            agreed
            {#if loop.audit.agreement !== null}
              ({(loop.audit.agreement * 100).toFixed(1)} percent{#if loop.audit.lower_bound !== null},
                lower bound {(loop.audit.lower_bound * 100).toFixed(1)} percent{/if}){/if}.
            {formatCount(loop.audit.crops_spent)} audit crops spent.
          </p>
        {/if}
      </div>
    {/if}
  </div>
{/if}
