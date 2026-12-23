<script lang="ts">
  /**
   * Source tag / identifier prefix / skip-lookup controls, Start/Pause/
   * Resume/Cancel, a progress bar, totals chips and the per-file results
   * (Ingest UI plan §A.2/§A.4). A library has no curation detail: no source
   * tag, crop or vector counts, and a link to Photos when the run is over.
   */
  import { resolve } from '$app/paths';
  import IngestRunResults, {
    resultTabs,
  } from '$lib/components/ingest/IngestRunResults.svelte';
  import Disclosure from '$components/ui/Disclosure.svelte';
  import Button from '$components/ui/Button.svelte';
  import SkipStages from '$components/processing/SkipStages.svelte';
  import { untrack } from 'svelte';
  import { beforeNavigate } from '$app/navigation';
  import { formatBytes } from '$lib/format/bytes';
  import { projectHref } from '$lib/projectPaths';
  import { panelFor } from '$lib/projects/projectPanels';
  import { projectsStore } from '$stores/projects.svelte';
  import { ingestPathLookup, ingestUpload } from '$lib/api_ingest';
  import { directUpload } from '$lib/ingest/directUpload';
  import type { IngestFile } from '$lib/ingest/fileSource';
  import {
    DEFAULT_UPLOAD_CONCURRENCY,
    LARGE_SELECTION_HINT,
    type ResolvedIngestConfig,
  } from '$lib/ingest/ingestConfig';
  import {
    createIngestRun,
    type IngestRunState,
  } from '$lib/ingest/ingestRunController.svelte';
  import type { IngestResultKind } from '$lib/ingest/ingestResults.svelte';
  import { findIngestShell } from '$lib/ingest/ingestShell.svelte';
  import { skipsOf, type StageName } from '$lib/processing/skipStages';

  interface Props {
    files: IngestFile[];
    config: ResolvedIngestConfig;
    onChunkDone?: () => void;
    onStateChange?: (state: IngestRunState) => void;
  }
  let { files, config, onChunkDone, onStateChange }: Props = $props();

  let source = $state('upload');
  let identifierPrefix = $state('upload/');
  let identifierPrefixTouched = $state(false);
  let skipLookup = $state(false);
  let skippedStages = $state<StageName[]>([]);
  const shell = findIngestShell();
  $effect(() => {
    if (shell) shell.skipped = skippedStages;
    return () => {
      if (shell) shell.skipped = [];
    };
  });
  let concurrency = $state(DEFAULT_UPLOAD_CONCURRENCY);
  let activeTab = $state<IngestResultKind>('failed');
  /** Each run and retry gets fresh filters and pages in the results. */
  let runNumber = $state(0);
  const internals = $derived(panelFor(projectsStore.kind, 'ingest-internals'));
  /** A curation upload counts indexed items; a library's owner reads about photos. */
  const words = $derived(
    internals
      ? {
          queued: 'queued',
          skipped: 'skipped',
          successful: 'successful',
          skipLabel: 'Skip the already-indexed check',
        }
      : {
          queued: 'to upload',
          skipped: 'already there',
          successful: 'added',
          skipLabel: 'Skip the already-in-library check',
        },
  );

  $effect(() => {
    if (!identifierPrefixTouched) identifierPrefix = `${source}/`;
  });

  // Snapshot-on-construction, deliberately: the controller reads
  // `config`/`concurrency`/`onChunkDone` once, at creation, not
  // reactively on every change (there is exactly one controller per
  // mounted panel, and changing the concurrency knob mid-run only takes
  // effect on the next run). `untrack` documents that intent instead of
  // silencing the compiler's "only captures the initial value" warning.
  const run = untrack(() =>
    createIngestRun({
      lookup: ingestPathLookup,
      upload: config.uploadDirect ? directUpload : ingestUpload,
      config,
      concurrency,
      onChunkDone,
    }),
  );

  $effect(() => {
    onStateChange?.(run.state);
  });

  const isRunning = $derived(
    run.state === 'uploading' || run.state === 'prefiltering' || run.state === 'waiting',
  );
  const isPaused = $derived(run.state === 'paused');

  /** Land on a tab that has rows: a duplicate-only re-upload would otherwise open on an
   *  empty Failed tab. */
  function showRows(): void {
    if (run.results.countOf(activeTab) > 0) return;
    activeTab =
      resultTabs(internals).find((t) => run.results.countOf(t.kind) > 0)?.kind ??
      'failed';
  }

  async function start(): Promise<void> {
    runNumber += 1;
    await run.start(files, {
      source,
      identifierPrefix,
      skipLookup,
      photoWords: !internals,
      stages: skipsOf(skippedStages),
    });
    showRows();
  }

  async function retryFailed(): Promise<void> {
    runNumber += 1;
    await run.retryFailed();
    showRows();
  }

  function onBeforeUnload(e: BeforeUnloadEvent): void {
    if (isRunning || isPaused) {
      e.preventDefault();
      e.returnValue = '';
    }
  }

  beforeNavigate((nav) => {
    if (isRunning || isPaused) {
      const ok = confirm(
        'An upload is in progress; leaving cancels it. Re-selecting the same folder later resumes.',
      );
      if (!ok) nav.cancel();
    }
  });

  $effect(() => {
    window.addEventListener('beforeunload', onBeforeUnload);
    return () => window.removeEventListener('beforeunload', onBeforeUnload);
  });

  const progressPct = $derived(
    run.totals.queued_bytes > 0
      ? Math.round((run.totals.uploaded_bytes / run.totals.queued_bytes) * 100)
      : 0,
  );
  const allSent = $derived(run.totals.uploaded_bytes >= run.totals.queued_bytes);
  const notSent = $derived(run.results.countOf('not_sent'));
  const inLibrary = $derived(
    run.totals.successful + run.totals.duplicates + run.totals.skipped_known,
  );
</script>

<div class="space-y-3">
  {#if files.length >= LARGE_SELECTION_HINT}
    <p class="text-meta text-warn-text">
      Large selection ({files.length} files) — the command-line uploader (<code>
        scripts/curation/ingest_upload.py
      </code> on the backend) is faster for very large archives.
    </p>
  {/if}

  <div class="flex gap-2">
    {#if isRunning}
      <button class="btn" type="button" onclick={() => run.pause()}>Pause</button>
    {:else if isPaused}
      <button class="btn" type="button" onclick={() => run.resume()}> Resume </button>
    {:else}
      <Button
        variant="primary"
        disabled={files.length === 0}
        disabledReason="Choose the photos to upload first."
        onclick={() => void start()}
      >
        Start
      </Button>
    {/if}
    {#if isRunning || isPaused}
      <button class="btn btn-danger" type="button" onclick={() => run.cancel()}>
        Cancel
      </button>
    {/if}
    {#if run.results.retryable().length > 0 && !isRunning && !isPaused}
      <button class="btn" type="button" onclick={() => void retryFailed()}>
        {notSent > 0 ? 'Retry' : 'Retry failed'}
      </button>
    {/if}
  </div>
  {#if files.length === 0 && !isRunning && !isPaused}
    <p class="text-meta text-fg-2" data-testid="ingest-start-hint">
      Next step: choose the photos to upload. Start turns on once you have.
    </p>
  {/if}

  <Disclosure data-testid="ingest-advanced" class="text-meta" summaryClass="text-fg-2">
    {#snippet summary()}
      <span class="flex flex-col">
        <span>Advanced</span>
        <span class="text-caption text-fg-3">
          {internals
            ? 'Source tag, identifier prefix, the already-indexed check and upload speed.'
            : 'The already-in-library check and upload speed.'}
        </span>
      </span>
    {/snippet}
    <div class="mt-2 flex flex-wrap items-end gap-3 rounded border border-line p-3">
      {#if internals}
        <label class="text-meta text-fg-2">
          Source tag
          <input class="input input-sm block" bind:value={source} disabled={isRunning} />
        </label>
      {/if}
      <label class="flex items-center gap-1.5 text-meta text-fg-2">
        <input type="checkbox" bind:checked={skipLookup} disabled={isRunning} />
        {words.skipLabel}
      </label>
      {#if internals}
        <label class="text-meta text-fg-2">
          Identifier prefix
          <input
            class="input input-sm block"
            value={identifierPrefix}
            disabled={isRunning}
            oninput={(e) => {
              identifierPrefixTouched = true;
              identifierPrefix = (e.currentTarget as HTMLInputElement).value;
            }}
          />
        </label>
      {/if}
      <label class="text-meta text-fg-2">
        Concurrency
        <input
          class="input input-sm block w-16"
          type="number"
          min="1"
          max="4"
          bind:value={concurrency}
          disabled={isRunning}
        />
      </label>
    </div>
  </Disclosure>

  <SkipStages
    bind:skipped={skippedStages}
    disabled={isRunning}
    unavailable={config.uploadDirect
      ? 'Skipping stages is not available for uploads sent straight to the bucket yet.'
      : undefined}
  />

  {#if run.pauseReason}
    <p class="text-meta text-warn-text">Paused — {run.pauseReason}</p>
  {/if}
  {#if run.waitReason}
    <p class="text-meta text-fg-2" role="status" data-testid="ingest-run-waiting">
      {run.waitReason}
    </p>
  {/if}
  {#if run.errorReason}
    <p class="text-meta text-danger-text" role="alert" data-testid="ingest-run-error">
      {run.errorReason}
    </p>
  {/if}

  {#if run.totals.queued === 0 && run.totals.skipped_known > 0 && run.state === 'done'}
    <!-- Every selected file was already indexed, so nothing was
         sent. Say so instead of rendering nothing. -->
    <p class="text-meta text-fg-2" data-testid="ingest-all-skipped">
      {#if internals}
        Nothing uploaded: {run.totals.skipped_known} already indexed (the backend already has
        these files).
      {:else}
        Nothing uploaded: {run.totals.skipped_known} already in your library.
      {/if}
      Tick "{words.skipLabel}" to send them anyway.
    </p>
  {/if}

  {#if run.totals.queued > 0 || run.results.size > 0}
    <div
      class="h-2 w-full overflow-hidden rounded bg-surface-2"
      role="progressbar"
      aria-label="Upload progress"
      aria-valuemin="0"
      aria-valuemax="100"
      aria-valuenow={progressPct}
    >
      <div
        class="h-full bg-accent-fill transition-[width]"
        style="width: {progressPct}%"
      ></div>
    </div>
    {#if run.totals.queued_bytes > 0}
      <p class="text-meta text-fg-2" data-testid="ingest-progress-text">
        {formatBytes(run.totals.uploaded_bytes)} of {formatBytes(run.totals.queued_bytes)} sent{#if run.state === 'uploading' && allSent}.
          Waiting for the server to read it.{/if}
      </p>
    {/if}
    <div class="flex flex-wrap gap-2 text-meta">
      <span class="chip">{words.queued} {run.totals.queued}</span>
      <span class="chip">{words.skipped} {run.totals.skipped_known}</span>
      <span class="chip">{words.successful} {run.totals.successful}</span>
      <span class="chip">duplicate {run.totals.duplicates}</span>
      <span class="chip">failed {run.totals.failed}</span>
      {#if notSent > 0}
        <span class="chip border-danger-line text-danger-text">not sent {notSent}</span>
      {/if}
      {#if internals}
        <span class="chip">crops indexed {run.totals.crops_indexed}</span>
        <span class="chip" data-testid="ingest-embedding-totals">
          embedded {run.totals.n_embedded} · not embedded {run.totals
            .n_not_embedded}{#if run.totals.n_embed_failed > 0}
            · encoder failed {run.totals
              .n_embed_failed}{/if}{#if run.totals.n_filtered > 0}
            · filtered out {run.totals.n_filtered}{/if}
        </span>
      {/if}
      {#if run.totals.detector_failures > 0}
        <span
          class="chip border-warn-line text-warn-text"
          title="These images ingested, but a later detector failed on them (only the other detectors' boxes were stored). See the per-file results."
          data-testid="ingest-secondary-failures"
        >
          detector failed {run.totals.detector_failures}
        </span>
      {/if}
    </div>

    {#if !internals && !isRunning && !isPaused && inLibrary > 0}
      <a
        class="btn inline-flex"
        href={resolve(projectHref('/library'))}
        data-testid="ingest-see-photos"
      >
        See your photos
      </a>
    {/if}

    {#key runNumber}
      <IngestRunResults results={run.results} {internals} bind:activeTab />
    {/key}
  {/if}
</div>
