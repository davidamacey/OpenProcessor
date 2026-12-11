<script lang="ts">
  import ScrollRegion from '$components/ui/ScrollRegion.svelte';
  /**
   * Bulk ingest of a server folder or manifest as a background run: start it,
   * watch live progress and rates, cancel it, resume it. The run lives in the
   * backend (the same runner the command line drives); this panel renders the
   * served run and sends start/cancel. All state is in `bulkIngestController`.
   */
  import Disclosure from '$components/ui/Disclosure.svelte';
  import SkipStages from '$components/processing/SkipStages.svelte';
  import { onDestroy, onMount } from 'svelte';
  import {
    BulkIngest,
    FAILURES_PAGE_SIZE,
  } from '$lib/ingest/bulkIngestController.svelte';
  import { findIngestShell } from '$lib/ingest/ingestShell.svelte';
  import { formatDuration } from '$lib/format/duration';
  import {
    decodeRouteRows,
    headlineRate,
    progressPercent,
    stageRows,
  } from '$lib/ingest/bulkIngestFormat';
  import BulkPreviewResult from './BulkPreviewResult.svelte';
  import type { BulkIngestStatus } from '$lib/types_bulkIngest';

  interface Props {
    /** Injected in tests. */
    controller?: BulkIngest;
  }
  let { controller = new BulkIngest() }: Props = $props();

  const shell = findIngestShell();
  $effect(() => {
    if (shell) shell.skipped = controller.form.skipped;
    return () => {
      if (shell) shell.skipped = [];
    };
  });

  onMount(() => void controller.init());
  onDestroy(() => controller.stop());

  const STATUS_TONE: Record<BulkIngestStatus, string> = {
    queued: 'text-fg-2',
    running: 'text-accent-text',
    cancelling: 'text-warn-text',
    completed: 'text-success-text',
    completed_with_errors: 'text-warn-text',
    failed: 'text-danger-text',
    cancelled: 'text-warn-text',
    interrupted: 'text-warn-text',
  };

  const run = $derived(controller.run);
  const progress = $derived(run?.progress ?? null);
  const config = $derived(controller.config);
  const pathLabel = $derived(
    controller.form.kind === 'folder'
      ? 'Folder (a path inside the API container)'
      : 'Manifest file (one image path per line)',
  );
</script>

<div class="space-y-4" data-testid="bulk-ingest">
  {#if controller.configError}
    <p class="text-meta text-danger-text">
      Could not load bulk ingest: {controller.configError}
    </p>
  {:else if !config}
    <p class="text-meta text-fg-3">Loading…</p>
  {:else}
    <p class="text-meta text-fg-2">
      Ingest a whole folder or a list of images that already lie under a source root on
      the server. The run continues if you leave this page.
    </p>
    <ul class="text-meta text-fg-2" data-testid="bulk-roots">
      {#each config.source_roots as root (root)}
        <li class="break-all"><code>{root}</code></li>
      {/each}
    </ul>

    <form
      class="space-y-3"
      onsubmit={(e) => {
        e.preventDefault();
        void controller.start();
      }}
    >
      <div class="flex flex-wrap gap-4 text-meta text-fg-2">
        <label class="flex items-center gap-1">
          <input
            type="radio"
            name="bulk-kind"
            value="folder"
            bind:group={controller.form.kind}
            disabled={controller.live}
          /> Folder
        </label>
        <label class="flex items-center gap-1">
          <input
            type="radio"
            name="bulk-kind"
            value="manifest"
            bind:group={controller.form.kind}
            disabled={controller.live}
          /> Manifest
        </label>
      </div>
      <label class="block text-meta text-fg-2">
        {pathLabel}
        <input
          class="input block w-full font-mono text-meta"
          data-testid="bulk-path"
          placeholder={config.source_roots[0] ?? '/data/source/…'}
          bind:value={controller.form.path}
          disabled={controller.live}
        />
      </label>
      <div class="flex flex-wrap items-end gap-3">
        <label class="text-meta text-fg-2">
          Source tag
          <input
            class="input input-sm block"
            data-testid="bulk-source"
            bind:value={controller.form.source}
            disabled={controller.live}
          />
        </label>
        <button
          class="btn btn-primary btn-sm"
          type="submit"
          data-testid="bulk-start"
          disabled={!controller.canStart}
        >
          {controller.busy && !controller.live ? 'Starting…' : 'Start bulk ingest'}
        </button>
        <button
          class="btn btn-sm"
          type="button"
          data-testid="bulk-preview-button"
          title="Count the files and estimate time and vectors; nothing is ingested"
          disabled={!controller.previewing && !controller.canPreview}
          onclick={() => void controller.runPreview()}
        >
          {controller.previewing ? 'Scanning… (click to cancel)' : 'Preview'}
        </button>
      </div>
      <SkipStages bind:skipped={controller.form.skipped} disabled={controller.live} />
      <Disclosure class="text-meta text-fg-2">
        {#snippet summary()}Advanced{/snippet}
        <div class="mt-2 flex flex-wrap items-end gap-3">
          <label>
            File extensions
            <input
              class="input input-sm block"
              placeholder={config.default_extensions.join(',')}
              bind:value={controller.form.extensions}
              disabled={controller.live || controller.form.kind === 'manifest'}
            />
          </label>
          <label>
            Images per batch
            <input
              class="input input-sm block w-24"
              type="number"
              min="1"
              max={config.max_batch_size}
              placeholder={String(config.default_batch_size)}
              bind:value={controller.form.batchSize}
              disabled={controller.live}
            />
          </label>
          <label>
            Batches in flight
            <input
              class="input input-sm block w-24"
              type="number"
              min="1"
              max={config.max_concurrency}
              placeholder={String(config.default_concurrency)}
              bind:value={controller.form.concurrency}
              disabled={controller.live}
            />
          </label>
        </div>
      </Disclosure>
    </form>

    {#if controller.previewError}
      <p class="text-meta text-danger-text" data-testid="bulk-preview-error">
        {controller.previewError}
      </p>
    {/if}
    {#if controller.preview}
      <BulkPreviewResult preview={controller.preview} config={config.preview} />
    {/if}

    {#if controller.actionError}
      <p class="text-meta text-danger-text" data-testid="bulk-action-error">
        {controller.actionError}
      </p>
    {/if}
    {#if controller.loadError}
      <p class="text-meta text-warn-text" data-testid="bulk-load-error">
        Could not refresh: {controller.loadError}
      </p>
    {/if}

    {#if run && progress}
      <section
        class="space-y-3 rounded border border-line p-3"
        data-testid="bulk-run"
        data-status={run.status}
      >
        <div class="flex flex-wrap items-baseline justify-between gap-2">
          <p class="min-w-0 text-meta text-fg-2">
            <code class="break-all">{run.source.label ?? run.source.path}</code>
          </p>
          <span
            class="text-body font-semibold {STATUS_TONE[run.status]}"
            data-testid="bulk-status"
          >
            {run.cancel_requested ? 'cancelling…' : run.status.replaceAll('_', ' ')}
          </span>
        </div>

        <div
          class="h-2 w-full overflow-hidden rounded bg-surface-2"
          role="progressbar"
          aria-valuemin="0"
          aria-valuemax="100"
          aria-valuenow={progressPercent(progress)}
        >
          <div
            class="h-full bg-accent-fill transition-[width]"
            style="width: {progressPercent(progress)}%"
          ></div>
        </div>
        <p class="text-meta text-fg-2" data-testid="bulk-counts">
          {progress.processed} of {progress.discovered}{progress.discovery_complete
            ? ''
            : run.can_cancel
              ? '+ (still scanning)'
              : '+ (found before it stopped)'} images
          {#if progress.skipped > 0}· {progress.skipped} already stored by this run{/if}
        </p>
        {#if progress.unreadable > 0}
          <div class="text-meta text-warn-text" data-testid="bulk-unreadable">
            <p>{progress.unreadable} entries could not be read and were skipped.</p>
            <ul class="mt-1">
              {#each progress.unreadable_samples as path (path)}
                <li class="break-all text-fg-2"><code>{path}</code></li>
              {/each}
            </ul>
          </div>
        {/if}
        <div class="flex flex-wrap gap-2 text-meta">
          <span class="chip" data-testid="bulk-ingested">
            ingested {progress.ingested}
          </span>
          <span class="chip">duplicate {progress.duplicates}</span>
          <span
            class="chip {progress.failed > 0
              ? 'border-danger-line text-danger-text'
              : ''}"
          >
            failed {progress.failed}
          </span>
          <span class="chip">crops {progress.crops_indexed}</span>
          <span class="chip">
            embedded {progress.n_embedded} · not embedded {progress.n_not_embedded}{#if progress.n_embed_failed > 0}
              · encoder failed {progress.n_embed_failed}{/if}
          </span>
        </div>
        <dl class="grid grid-cols-2 gap-x-4 gap-y-1 text-meta sm:grid-cols-4">
          <div>
            <dt class="text-fg-3">Speed</dt>
            <dd class="text-fg-1" data-testid="bulk-rate">
              {headlineRate(progress, run.can_cancel)?.toFixed(1) ?? '--'} img/s
            </dd>
          </div>
          <div>
            <dt class="text-fg-3">Run average</dt>
            <dd class="text-fg-1">
              {progress.images_per_s?.toFixed(1) ?? '--'} img/s
            </dd>
          </div>
          <div>
            <dt class="text-fg-3">Time left</dt>
            <dd class="text-fg-1" data-testid="bulk-eta">
              {formatDuration(progress.eta_s, '--')}
            </dd>
          </div>
          <div>
            <dt class="text-fg-3">Elapsed</dt>
            <dd class="text-fg-1">{formatDuration(progress.elapsed_s, '--')}</dd>
          </div>
          <div>
            <dt class="text-fg-3">In flight</dt>
            <dd class="text-fg-1">{progress.in_flight}</dd>
          </div>
          <div>
            <dt class="text-fg-3">Batches</dt>
            <dd class="text-fg-1">
              {run.options.batch_size} × {run.options.concurrency}
            </dd>
          </div>
        </dl>

        {#if run.error}
          <p class="text-meta text-danger-text" data-testid="bulk-run-error">
            {run.error}
          </p>
        {/if}

        <div class="flex flex-wrap gap-2">
          {#if run.can_cancel}
            <button
              class="btn btn-danger btn-sm"
              type="button"
              data-testid="bulk-cancel"
              disabled={controller.busy || run.cancel_requested}
              onclick={() => void controller.cancel()}
            >
              Cancel
            </button>
          {/if}
          {#if run.can_resume}
            <button
              class="btn btn-primary btn-sm"
              type="button"
              data-testid="bulk-resume"
              disabled={controller.busy}
              onclick={() => void controller.resume(run)}
            >
              Resume
            </button>
            <span class="self-center text-meta text-fg-3">
              Images already stored are skipped.
            </span>
          {/if}
        </div>

        {#if stageRows(run).length > 0}
          <Disclosure class="text-meta text-fg-2">
            {#snippet summary()}Where the time went{/snippet}
            <table class="mt-2 w-full max-w-md" data-testid="bulk-stages">
              <tbody>
                {#each stageRows(run) as [stage, seconds] (stage)}
                  <tr>
                    <td class="pr-4">{stage}</td>
                    <td class="text-right">{seconds.toFixed(1)} s</td>
                  </tr>
                {/each}
              </tbody>
            </table>
            <p class="mt-1 text-fg-3">
              Seconds summed over concurrent work, so a stage can exceed the elapsed time.
            </p>
          </Disclosure>
        {/if}

        {#if run.stage_s_unavailable}
          <p class="text-meta text-fg-3" data-testid="bulk-stages-unavailable">
            Where the time went could not be read this time.
          </p>
        {/if}

        {#if decodeRouteRows(run).length > 0}
          <Disclosure class="text-meta text-fg-2">
            {#snippet summary()}How the photos were decoded{/snippet}
            <table class="mt-2 w-full max-w-md" data-testid="bulk-decode-routes">
              <tbody>
                {#each decodeRouteRows(run) as [route, photos] (route)}
                  <tr>
                    <td class="pr-4">{route}</td>
                    <td class="text-right">{photos}</td>
                  </tr>
                {/each}
              </tbody>
            </table>
            <p class="mt-1 text-fg-3">
              gpu is the GPU decode; cpu_ followed by a reason is a photo that took the
              CPU path.
            </p>
          </Disclosure>
        {/if}

        {#if controller.failures && controller.failures.total > 0}
          <div class="space-y-1" data-testid="bulk-failures">
            <p class="text-meta font-semibold text-danger-text">
              {controller.failures.total} failed image{controller.failures.total === 1
                ? ''
                : 's'}
            </p>
            <ScrollRegion label="Failed files" class="max-h-48">
              <ul class="text-meta">
                {#each controller.failures.items as f (f.path)}
                  <li class="border-b border-line py-1 break-all">
                    <code>{f.path}</code>
                    <span class="text-fg-3"> [{f.error_kind}]</span>
                    <span class="text-danger-text"> — {f.error}</span>
                  </li>
                {/each}
              </ul>
            </ScrollRegion>
            {#if controller.failures.total > FAILURES_PAGE_SIZE}
              <div class="flex gap-2 text-meta">
                <button
                  class="btn btn-sm"
                  type="button"
                  disabled={controller.failuresOffset === 0}
                  onclick={() =>
                    void controller.loadFailures(
                      Math.max(0, controller.failuresOffset - FAILURES_PAGE_SIZE),
                    )}
                >
                  Previous
                </button>
                <button
                  class="btn btn-sm"
                  type="button"
                  disabled={controller.failuresOffset + FAILURES_PAGE_SIZE >=
                    controller.failures.total}
                  onclick={() =>
                    void controller.loadFailures(
                      controller.failuresOffset + FAILURES_PAGE_SIZE,
                    )}
                >
                  Next
                </button>
              </div>
            {/if}
          </div>
        {/if}
      </section>
    {/if}

    {#if controller.recent.length > 1}
      <Disclosure data-testid="bulk-recent" class="text-meta text-fg-2">
        {#snippet summary()}Recent runs{/snippet}
        <ul class="mt-2 space-y-1">
          {#each controller.recent as r (r.run_id)}
            <li class="flex flex-wrap items-baseline gap-2">
              <code class="break-all">{r.source.label ?? r.source.path}</code>
              <span class={STATUS_TONE[r.status]}>{r.status.replaceAll('_', ' ')}</span>
              <span>{r.progress.ingested} ingested · {r.progress.failed} failed</span>
              <button
                class="text-accent-text hover:underline"
                type="button"
                onclick={() => controller.select(r)}
              >
                View
              </button>
            </li>
          {/each}
        </ul>
      </Disclosure>
    {/if}
  {/if}
</div>
