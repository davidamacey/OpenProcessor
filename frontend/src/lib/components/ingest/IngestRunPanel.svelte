<script lang="ts">
  import ScrollRegion from '$components/ui/ScrollRegion.svelte';
  /**
   * Source tag / identifier prefix / skip-lookup controls, Start/Pause/
   * Resume/Cancel, a progress bar, totals chips, and paged per-file
   * results with a CSV download
   * (Ingest UI plan §A.2/§A.4).
   */
  import Disclosure from '$components/ui/Disclosure.svelte';
  import Button from '$components/ui/Button.svelte';
  import SkipStages from '$components/processing/SkipStages.svelte';
  import { untrack } from 'svelte';
  import { beforeNavigate } from '$app/navigation';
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
  // BA-7: the Failed tab's error_kind filter chip. `null` = no filter
  // (every failed result shows). Only meaningful on the 'failed' tab.
  let errorKindFilter = $state<string | null>(null);
  let notEmbeddedOnly = $state(false);
  const PAGE_SIZE = 100;
  let pageOffset = $state<Record<IngestResultKind, number>>({
    ingested: 0,
    duplicate: 0,
    failed: 0,
    skipped: 0,
    not_sent: 0,
  });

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

  const isRunning = $derived(run.state === 'uploading' || run.state === 'prefiltering');
  const isPaused = $derived(run.state === 'paused');

  async function start(): Promise<void> {
    pageOffset = { ingested: 0, duplicate: 0, failed: 0, skipped: 0, not_sent: 0 };
    await run.start(files, {
      source,
      identifierPrefix,
      skipLookup,
      stages: skipsOf(skippedStages),
    });
    // land on a tab that actually has rows (a duplicate-only
    // re-upload otherwise opened on an empty Failed tab).
    if (run.results.countOf(activeTab) === 0) {
      activeTab = TABS.find((t) => run.results.countOf(t.kind) > 0)?.kind ?? activeTab;
    }
  }

  async function retryFailed(): Promise<void> {
    await run.retryFailed();
  }

  function downloadCsv(): void {
    const blob = new Blob([run.results.toCsv()], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'ingest-results.csv';
    a.click();
    URL.revokeObjectURL(url);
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
    run.totals.queued > 0
      ? Math.round(
          ((run.totals.successful + run.totals.duplicates + run.totals.failed) /
            run.totals.queued) *
            100,
        )
      : 0,
  );

  const TABS: { kind: IngestResultKind; label: string }[] = [
    { kind: 'failed', label: 'Failed' },
    { kind: 'duplicate', label: 'Duplicate' },
    { kind: 'ingested', label: 'Ingested' },
    { kind: 'skipped', label: 'Skipped' },
  ];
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
    {#if run.results.retryable().length > 0 && !isRunning}
      <button class="btn" type="button" onclick={() => void retryFailed()}>
        Retry failed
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
          Source tag, identifier prefix, the already-indexed check and upload speed.
        </span>
      </span>
    {/snippet}
    <div class="mt-2 flex flex-wrap items-end gap-3 rounded border border-line p-3">
      <label class="text-meta text-fg-2">
        Source tag
        <input class="input input-sm block" bind:value={source} disabled={isRunning} />
      </label>
      <label class="flex items-center gap-1.5 text-meta text-fg-2">
        <input type="checkbox" bind:checked={skipLookup} disabled={isRunning} />
        Skip the already-indexed check
      </label>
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
  {#if run.errorReason}
    <p class="text-meta text-danger-text">{run.errorReason}</p>
  {/if}

  {#if run.totals.queued === 0 && run.totals.skipped_known > 0 && run.state === 'done'}
    <!-- Every selected file was already indexed, so nothing was
         sent. Say so instead of rendering nothing. -->
    <p class="text-meta text-fg-2" data-testid="ingest-all-skipped">
      Nothing uploaded: {run.totals.skipped_known} already indexed (the backend already has
      these files). Tick "Skip the already-indexed check" to send them anyway.
    </p>
  {/if}

  {#if run.totals.queued > 0 || run.results.size > 0}
    <div class="h-2 w-full overflow-hidden rounded bg-surface-2">
      <div
        class="h-full bg-accent-fill transition-[width]"
        style="width: {progressPct}%"
      ></div>
    </div>
    <div class="flex flex-wrap gap-2 text-meta">
      <span class="chip">queued {run.totals.queued}</span>
      <span class="chip">skipped {run.totals.skipped_known}</span>
      <span class="chip">successful {run.totals.successful}</span>
      <span class="chip">duplicate {run.totals.duplicates}</span>
      <span class="chip">failed {run.totals.failed}</span>
      <span class="chip">crops indexed {run.totals.crops_indexed}</span>
      <span class="chip" data-testid="ingest-embedding-totals">
        embedded {run.totals.n_embedded} · not embedded {run.totals
          .n_not_embedded}{#if run.totals.n_embed_failed > 0}
          · encoder failed {run.totals.n_embed_failed}{/if}{#if run.totals.n_filtered > 0}
          · filtered out {run.totals.n_filtered}{/if}
      </span>
      {#if run.totals.detector_failures > 0}
        <span
          class="chip border-warn-line text-warn-text"
          title="These images ingested, but a later detector failed on them (only the other detectors' boxes were stored). See the Ingested tab."
          data-testid="ingest-secondary-failures"
        >
          detector failed {run.totals.detector_failures}
        </span>
      {/if}
    </div>

    <div>
      <div class="flex gap-1 border-b border-line text-meta">
        {#each TABS as t (t.kind)}
          <button
            class="px-2 py-1 {activeTab === t.kind
              ? 'border-b-2 border-accent text-white'
              : 'text-fg-2'}"
            type="button"
            onclick={() => {
              activeTab = t.kind;
              errorKindFilter = null;
            }}
          >
            {t.label} ({run.results.countOf(t.kind)})
          </button>
        {/each}
        <span class="grow"></span>
        <button class="btn btn-sm" type="button" onclick={downloadCsv}>
          Download CSV
        </button>
      </div>

      {#if activeTab === 'failed' && run.results.errorKindCounts().length > 0}
        <!-- BA-7: group/filter Failed by the served error_kind. -->
        <div class="flex flex-wrap gap-1 border-b border-line py-2 text-meta">
          <button
            class="chip {errorKindFilter === null
              ? 'bg-accent-soft text-accent-text'
              : ''}"
            type="button"
            onclick={() => (errorKindFilter = null)}
          >
            all ({run.totals.failed})
          </button>
          {#each run.results.errorKindCounts() as [kind, count] (kind)}
            <button
              class="chip {errorKindFilter === kind
                ? 'bg-accent-soft text-accent-text'
                : ''}"
              type="button"
              onclick={() => (errorKindFilter = kind)}
            >
              {kind} ({count})
            </button>
          {/each}
        </div>
      {/if}

      {#if activeTab === 'ingested' && run.results.countNotEmbedded() > 0}
        <div class="flex gap-1 border-b border-line py-2 text-meta">
          <button
            class="chip border-warn-line text-warn-text {notEmbeddedOnly
              ? 'bg-warn-soft'
              : ''}"
            type="button"
            data-testid="ingest-not-embedded-chip"
            onclick={() => (notEmbeddedOnly = !notEmbeddedOnly)}
          >
            not embedded ({run.results.countNotEmbedded()})
          </button>
        </div>
      {/if}
      <ScrollRegion label="Ingest results" class="max-h-64">
        <ul class="text-meta">
          {#each run.results.page(activeTab, pageOffset[activeTab], PAGE_SIZE, activeTab === 'failed' ? (errorKindFilter ?? undefined) : undefined, activeTab === 'ingested' && notEmbeddedOnly) as [id, r] (id)}
            <li class="border-b border-line py-1">
              <code>{r.identifier}</code>
              {#if r.error_kind}
                <span class="text-fg-3"> [{r.error_kind}]</span>
              {/if}
              {#if r.error}
                <span class="text-danger-text"> — {r.error}</span>
              {/if}
              {#if r.n_embedded != null || r.n_not_embedded}
                <span class="text-fg-3">
                  — embedded {r.n_embedded ?? 0} / not embedded {r.n_not_embedded ??
                    0}{#if r.n_embed_failed}
                    ({r.n_embed_failed} encoder failed){/if}
                </span>
              {/if}
              {#each r.detector_errors ?? [] as e (e.detector)}
                <span class="text-warn-text">
                  — detector {e.model} failed: {e.error}
                </span>
              {/each}
            </li>
          {/each}
        </ul>
      </ScrollRegion>
      {#if (activeTab === 'failed' && errorKindFilter !== null ? run.results.countOfErrorKind(errorKindFilter) : run.results.countOf(activeTab)) > PAGE_SIZE}
        <div class="flex justify-between text-meta">
          <button
            class="btn btn-sm"
            type="button"
            disabled={pageOffset[activeTab] === 0}
            onclick={() =>
              (pageOffset = {
                ...pageOffset,
                [activeTab]: Math.max(0, pageOffset[activeTab] - PAGE_SIZE),
              })}
          >
            Prev
          </button>
          <button
            class="btn btn-sm"
            type="button"
            disabled={pageOffset[activeTab] + PAGE_SIZE >=
              (activeTab === 'failed' && errorKindFilter !== null
                ? run.results.countOfErrorKind(errorKindFilter)
                : run.results.countOf(activeTab))}
            onclick={() =>
              (pageOffset = {
                ...pageOffset,
                [activeTab]: pageOffset[activeTab] + PAGE_SIZE,
              })}
          >
            Next
          </button>
        </div>
      {/if}
    </div>
  {/if}
</div>
