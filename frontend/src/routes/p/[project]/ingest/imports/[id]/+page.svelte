<script lang="ts">
  /**
   * `/ingest/imports/[id]` — one import job, rendered inside the Ingest layout with the Import
   * tab current. Everything shown is the served job; `ImportJob` follows it.
   */
  import Disclosure from '$components/ui/Disclosure.svelte';
  import { page } from '$app/state';
  import { resolve } from '$app/paths';
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import DatasetsGate from '$components/datasets/DatasetsGate.svelte';
  import DatasetIssueList from '$components/datasets/DatasetIssueList.svelte';
  import { datasetsAvailability } from '$lib/datasets/datasetsAvailability.svelte';
  import { createImportJob, PAGE_SIZE } from '$lib/datasets/importJobController.svelte';
  import { projectHref } from '$lib/projectPaths';
  import { setCrumbName } from '$stores/crumbName.svelte';
  import type { DatasetImportReport, NextStep } from '$lib/types_import';

  const importId = $derived(page.params.id ?? '');
  const job = $derived(createImportJob(importId));

  $effect(() => {
    if (datasetsAvailability.available !== true) return;
    const j = job;
    j.start();
    return () => j.stop();
  });

  // The breadcrumb's last crumb is the import's name, not its id.
  $effect(() => {
    const j = job.job;
    if (j) setCrumbName(page.url.pathname, j.name ?? j.import_id);
  });

  let confirm = $state<'cancel' | 'resume' | 'undo' | null>(null);
  let pendingStep = $state<NextStep | null>(null);
  let undoChoices = $state({ remove_images: true, deprecate_created_classes: true });

  function openUndo(): void {
    confirm = 'undo';
    void job.undoDryRun(undoChoices);
  }

  function setUndoChoice(
    key: 'remove_images' | 'deprecate_created_classes',
    v: boolean,
  ): void {
    undoChoices = { ...undoChoices, [key]: v };
    void job.undoDryRun(undoChoices);
  }

  async function doConfirm(): Promise<void> {
    const which = confirm;
    let ok = false;
    if (which === 'cancel') ok = await job.cancel();
    else if (which === 'resume') ok = await job.resume();
    else if (which === 'undo') ok = await job.undoApply(undoChoices);
    if (ok) confirm = null;
  }

  async function doStep(): Promise<void> {
    const s = pendingStep;
    if (!s) return;
    if (await job.runNextStep(s)) pendingStep = null;
  }

  const REPORT_ROWS: Array<[keyof Omit<DatasetImportReport, 'disagreements'>, string]> = [
    ['images_created', 'Images created'],
    ['images_reused', 'Images reused'],
    ['items_created', 'Items created'],
    ['items_updated', 'Items updated'],
    ['items_noop', 'Items unchanged'],
    ['labels_written', 'Labels written'],
    ['boxes_written', 'Region boxes written'],
    ['standalone_regions', 'Standalone regions'],
    ['negatives', 'Negatives'],
    ['unlabeled', 'Unlabeled'],
    ['parents_detected', 'Parents detected'],
    ['proposals_created', 'Proposals created'],
    ['proposals_merged', 'Proposals merged'],
    ['holdout_frozen', 'Held out (test)'],
    ['label_conflicts_locked', 'Conflicts with locked labels'],
  ];

  const pct = (done: number, total: number): number =>
    total > 0 ? Math.min(100, (done / total) * 100) : 0;
</script>

<div class="mt-4 space-y-6">
  <DatasetsGate>
    {#snippet children(formats)}
      {#if job.loadError && !job.job}
        <p class="text-body text-danger-text" data-testid="job-load-error">
          {job.loadError}
        </p>
      {:else if !job.job}
        <p class="text-body text-fg-3">Loading…</p>
      {:else}
        {@const j = job.job}
        <section
          class="space-y-3 rounded-lg border border-line p-4"
          data-testid="import-job"
        >
          <div class="flex flex-wrap items-center gap-3">
            <span class="text-body font-semibold text-fg-1">{j.name ?? j.import_id}</span>
            <span
              class="rounded border border-line-strong px-2 py-0.5 text-meta text-fg-1"
              data-testid="job-status"
              data-status={j.status}
            >
              {job.statusLabel(formats.status_labels)}
            </span>
            <span class="text-meta text-fg-3">
              {formats.formats.find((f) => f.format === j.source.format)?.label ??
                j.source.format}
              · <code>{j.source.root}</code>
            </span>
            <a
              class="link-meta ml-auto underline"
              data-testid="review-imported-link"
              href={resolve(
                projectHref(
                  `/workspace?view=detections&queue=imported&import_id=${encodeURIComponent(j.import_id)}`,
                ),
              )}
            >
              Review imported labels
            </a>
          </div>

          <div data-testid="job-progress">
            <div class="h-2 w-full overflow-hidden rounded bg-surface-2">
              <div
                class="h-full bg-accent"
                style="width: {pct(j.progress.images_done, j.progress.images_total)}%"
              ></div>
            </div>
            <p class="mt-1 text-meta text-fg-2">
              {j.progress.images_done.toLocaleString()} / {j.progress.images_total.toLocaleString()}
              images · {j.progress.chunks_done} / {j.progress.chunks_total} chunks
              {#if j.progress.images_failed > 0}
                · <span class="text-danger-text">
                  {j.progress.images_failed.toLocaleString()} failed
                </span>
              {/if}
              {#if j.progress.images_per_s != null}
                · {j.progress.images_per_s} images/s{/if}
              {#if j.progress.eta_s != null && j.poll_after_s != null}
                · about {j.progress.eta_s} s left{/if}
            </p>
          </div>

          {#if j.waiting_for}
            <p
              class="rounded border border-warn-line bg-warn-soft p-2 text-meta text-warn-text"
              data-testid="job-waiting"
            >
              Waiting for: {j.waiting_for}
            </p>
          {/if}

          {#if j.error}
            <p
              class="rounded border border-danger-line bg-danger-soft p-2 text-body text-danger-text"
              data-testid="job-error"
            >
              {j.error}
            </p>
          {/if}

          {#if job.loadError}
            <p class="text-meta text-warn-text">Could not refresh: {job.loadError}</p>
          {/if}

          <div class="flex flex-wrap gap-2">
            {#if job.canCancel}
              <button
                type="button"
                class="btn btn-sm"
                onclick={() => (confirm = 'cancel')}
              >
                Cancel import
              </button>
            {/if}
            {#if job.canResume}
              <button
                type="button"
                class="btn btn-sm"
                onclick={() => (confirm = 'resume')}
              >
                Resume
              </button>
            {/if}
            {#if job.canUndo}
              <button type="button" class="btn btn-sm" onclick={openUndo}>
                Undo import
              </button>
            {/if}
          </div>
          {#if job.refusalReasons.length > 0}
            <ul class="text-meta text-fg-3" data-testid="job-action-reasons">
              {#each job.refusalReasons as [name, reason] (name)}
                <li>{name}: {reason}</li>
              {/each}
            </ul>
          {/if}
          {#if job.actionError && !confirm && !pendingStep}
            <p class="text-body text-danger-text" data-testid="job-action-error">
              {job.actionError}
            </p>
          {/if}
        </section>

        <section class="rounded-lg border border-line p-4">
          <h2 class="mb-2 text-body font-semibold text-fg-1">Report</h2>
          <dl
            class="grid grid-cols-2 gap-x-4 gap-y-1 text-meta sm:grid-cols-3 lg:grid-cols-5"
          >
            {#each REPORT_ROWS as [key, label] (key)}
              <div>
                <dt class="text-fg-3">{label}</dt>
                <dd class="tabular-nums" data-testid="report-{key}">
                  {j.report[key].toLocaleString()}
                </dd>
              </div>
            {/each}
          </dl>
          {#if Object.keys(j.report.disagreements.counts).length > 0}
            <p class="mt-2 text-meta text-fg-2">
              Disagreements:
              {#each Object.entries(j.report.disagreements.counts) as [k, n], i (k)}{k}
                {n.toLocaleString()}{i <
                Object.keys(j.report.disagreements.counts).length - 1
                  ? ', '
                  : ''}{/each}
            </p>
          {/if}
        </section>

        {#if j.next_steps.length > 0}
          <section
            class="space-y-2 rounded-lg border border-line p-4"
            data-testid="next-steps"
          >
            <h2 class="text-body font-semibold text-fg-1">Next steps</h2>
            {#each j.next_steps as step (step.action + step.path)}
              <div class="flex flex-wrap items-center gap-2 text-meta">
                <button
                  type="button"
                  class="btn btn-sm"
                  onclick={() => (pendingStep = step)}
                >
                  {step.action}
                </button>
                <span class="text-fg-2">{step.reason}</span>
              </div>
            {/each}
          </section>
        {/if}

        <section class="rounded-lg border border-line p-4">
          <h2 class="mb-2 text-body font-semibold text-fg-1">Class mapping</h2>
          <table class="text-meta">
            <tbody>
              {#each j.mapping as m (m.dataset_class)}
                <tr class="border-t border-line">
                  <td class="py-1 pr-4 text-fg-2">{m.dataset_class}</td>
                  <td class="py-1 pr-4 text-fg-3">
                    {formats.mapping_actions.find(
                      (a) => a.value === (m.kind === 'item' ? 'map' : m.kind),
                    )?.label ?? m.kind}
                  </td>
                  <td class="py-1 text-fg-1">{m.class_name ?? '—'}</td>
                </tr>
              {/each}
            </tbody>
          </table>
        </section>

        {#if j.issues_summary.length > 0}
          <section class="rounded-lg border border-line p-4">
            <h2 class="mb-2 text-body font-semibold text-fg-1">Issues</h2>
            <DatasetIssueList issues={j.issues_summary} catalog={formats.issues} />
          </section>
        {/if}

        <Disclosure
          ontoggle={(e) => {
            if ((e.currentTarget as HTMLDetailsElement).open && !job.issues)
              void job.loadIssues(1);
          }}
          class="rounded-lg border border-line p-4"
          summaryClass="text-body font-semibold text-fg-1"
        >
          {#snippet summary()}All issues{/snippet}
          <div class="mt-2 space-y-2 text-meta">
            <select
              class="select select-sm"
              aria-label="Filter issues by code"
              value={job.issueCode}
              onchange={(e) => {
                job.issueCode = (e.currentTarget as HTMLSelectElement).value;
                void job.loadIssues(1);
              }}
            >
              <option value="">Every code</option>
              {#each formats.issues as c (c.code)}
                <option value={c.code}>{c.label}</option>
              {/each}
            </select>
            {#if job.issues}
              <DatasetIssueList issues={job.issues.items} catalog={formats.issues} />
              {@render Pager({
                page: job.issuesPage,
                total: job.issues.total,
                go: (p: number) => void job.loadIssues(p),
              })}
            {/if}
          </div>
        </Disclosure>

        <Disclosure
          ontoggle={(e) => {
            if ((e.currentTarget as HTMLDetailsElement).open && !job.entries)
              void job.loadEntries();
          }}
          class="rounded-lg border border-line p-4"
          summaryClass="text-body font-semibold text-fg-1"
        >
          {#snippet summary()}Images{/snippet}
          <div class="mt-2 space-y-2 text-meta">
            <div class="flex flex-wrap gap-2">
              {#each [['split', 'Split'], ['label_state', 'Label state'], ['status', 'Status']] as [key, label] (key)}
                <input
                  class="input input-sm w-36"
                  placeholder={label}
                  aria-label="Filter images by {label.toLowerCase()}"
                  value={job.entryFilters[key as 'split' | 'label_state' | 'status']}
                  onchange={(e) => {
                    job.entryFilters = {
                      ...job.entryFilters,
                      [key]: (e.currentTarget as HTMLInputElement).value.trim(),
                    };
                    void job.loadEntries();
                  }}
                />
              {/each}
            </div>
            {#if job.entries}
              <table class="w-full text-left">
                <thead class="text-fg-3">
                  <tr>
                    <th class="py-1 pr-3">File</th>
                    <th class="py-1 pr-3">Split</th>
                    <th class="py-1 pr-3">Label state</th>
                    <th class="py-1 pr-3">Status</th>
                    <th class="py-1">Error</th>
                  </tr>
                </thead>
                <tbody>
                  {#each job.entries.items as e (e.rel_path)}
                    <tr class="border-t border-line">
                      <td class="py-1 pr-3"><code>{e.rel_path}</code></td>
                      <td class="py-1 pr-3">{e.split ?? '—'}</td>
                      <td class="py-1 pr-3">{e.label_state}</td>
                      <td class="py-1 pr-3">{e.status}</td>
                      <td class="py-1 text-danger-text">{e.error_kind ?? ''}</td>
                    </tr>
                  {/each}
                </tbody>
              </table>
              <div class="flex items-center gap-2 text-meta text-fg-2">
                <button
                  type="button"
                  class="btn btn-sm"
                  disabled={!job.hasPreviousEntries}
                  onclick={() => void job.previousEntries()}
                >
                  Prev
                </button>
                <span>
                  page {job.entriesPage} · {job.entries.total.toLocaleString()} total
                </span>
                <button
                  type="button"
                  class="btn btn-sm"
                  disabled={!job.hasNextEntries}
                  onclick={() => void job.nextEntries()}
                >
                  Next
                </button>
              </div>
            {/if}
          </div>
        </Disclosure>
        {#if job.tablesError}<p class="text-meta text-danger-text">
            {job.tablesError}
          </p>{/if}

        {#if confirm === 'cancel'}
          <ConfirmDialog
            title="Cancel the import"
            confirmLabel="Cancel import"
            danger
            busy={job.busy}
            onconfirm={() => void doConfirm()}
            oncancel={() => (confirm = null)}
          >
            <p>Stop this import after the chunk in progress. It can be resumed later.</p>
            {#if job.actionError}<p class="text-danger-text">{job.actionError}</p>{/if}
          </ConfirmDialog>
        {:else if confirm === 'resume'}
          <ConfirmDialog
            title="Resume the import"
            confirmLabel="Resume"
            busy={job.busy}
            onconfirm={() => void doConfirm()}
            oncancel={() => (confirm = null)}
          >
            <p>Resume from the first chunk that did not finish.</p>
            {#if job.actionError}<p class="text-danger-text">{job.actionError}</p>{/if}
          </ConfirmDialog>
        {:else if confirm === 'undo'}
          <ConfirmDialog
            title="Undo the import"
            confirmLabel="Undo import"
            danger
            busy={job.busy}
            confirmDisabled={!job.undoReport}
            onconfirm={() => void doConfirm()}
            oncancel={() => (confirm = null)}
          >
            <label class="flex items-center gap-2">
              <input
                type="checkbox"
                checked={undoChoices.remove_images}
                onchange={(e) =>
                  setUndoChoice(
                    'remove_images',
                    (e.currentTarget as HTMLInputElement).checked,
                  )}
              />
              Erase the photos only this import added
            </label>
            <label class="flex items-center gap-2">
              <input
                type="checkbox"
                checked={undoChoices.deprecate_created_classes}
                onchange={(e) =>
                  setUndoChoice(
                    'deprecate_created_classes',
                    (e.currentTarget as HTMLInputElement).checked,
                  )}
              />
              Deprecate classes this import created
            </label>
            {#if job.undoReport}
              {@const r = job.undoReport}
              <dl
                class="grid grid-cols-2 gap-x-4 gap-y-0.5 text-meta"
                data-testid="undo-report"
              >
                <dt class="text-fg-3">Items deleted</dt>
                <dd class="tabular-nums">{r.items_deleted}</dd>
                <dt class="text-fg-3">Items restored</dt>
                <dd class="tabular-nums">{r.items_restored}</dd>
                <dt class="text-fg-3">Labels removed</dt>
                <dd class="tabular-nums">{r.class_labels_removed}</dd>
                <dt class="text-fg-3">Boxes removed</dt>
                <dd class="tabular-nums">{r.boxes_removed}</dd>
                <dt class="text-fg-3">Proposals deleted</dt>
                <dd class="tabular-nums">{r.proposals_deleted}</dd>
                <dt class="text-fg-3">Holdout flags cleared</dt>
                <dd class="tabular-nums">{r.holdout_flags_cleared}</dd>
                <dt class="text-fg-3">Images deleted</dt>
                <dd class="tabular-nums">{r.images_deleted}</dd>
                <dt class="text-fg-3">Images kept</dt>
                <dd class="tabular-nums">{r.images_kept}</dd>
              </dl>
              {#if r.items_kept_human_edited > 0 || r.boxes_kept_human_edited > 0}
                <p class="text-success-text" data-testid="undo-kept">
                  Your edits are kept: {r.items_kept_human_edited} items and
                  {r.boxes_kept_human_edited} boxes you changed stay as they are.
                </p>
              {/if}
              {#if r.classes_deprecated.length > 0}
                <p class="text-meta text-fg-2">
                  Classes to deprecate: {r.classes_deprecated.join(', ')}
                </p>
              {/if}
            {:else if !job.actionError}
              <p class="text-meta text-fg-3">Counting what the undo would change…</p>
            {/if}
            {#if job.actionError}<p class="text-danger-text">{job.actionError}</p>{/if}
          </ConfirmDialog>
        {/if}

        {#if pendingStep}
          <ConfirmDialog
            title={pendingStep.action}
            busy={job.busy}
            onconfirm={() => void doStep()}
            oncancel={() => (pendingStep = null)}
          >
            <p>{pendingStep.reason}</p>
            <p class="text-meta text-fg-3">
              <code>
                {pendingStep.method}
                {pendingStep.path}
              </code>
            </p>
            {#if job.actionError}<p class="text-danger-text">{job.actionError}</p>{/if}
          </ConfirmDialog>
        {/if}
      {/if}
    {/snippet}
  </DatasetsGate>
</div>

{#snippet Pager({
  page: p,
  total,
  go,
}: {
  page: number;
  total: number;
  go: (p: number) => void;
})}
  {@const pages = Math.max(1, Math.ceil(total / PAGE_SIZE))}
  <div class="flex items-center gap-2 text-meta text-fg-2">
    <button type="button" class="btn btn-sm" disabled={p <= 1} onclick={() => go(p - 1)}>
      Prev
    </button>
    <span>page {p} of {pages} · {total.toLocaleString()} total</span>
    <button
      type="button"
      class="btn btn-sm"
      disabled={p >= pages}
      onclick={() => go(p + 1)}
    >
      Next
    </button>
  </div>
{/snippet}
