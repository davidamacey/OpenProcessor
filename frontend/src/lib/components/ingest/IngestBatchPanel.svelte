<script lang="ts">
  import ScrollRegion from '$components/ui/ScrollRegion.svelte';
  import { apiErrorText } from '$lib/api_errors';
  /**
   * Piece 11 (Ingest UI plan
   * §A.6) — server-path ingest for images already reachable inside the
   * API container. `POST {API_PREFIX}/ingest/batch` predates OpenProcessor
   * #36; what #36 (BA-2) added is the served `source_roots` list this
   * panel is gated on and the served `batch.max_items` cap. The request
   * carries only an image path and a source tag: labeled data comes in
   * through the dataset import (`/datasets`), not through this call.
   *
   * One synchronous `POST /ingest/batch` call per submit — not chunked
   * like the upload run controller, since a server-path batch has no
   * per-file byte cost to the browser and the backend itself already
   * batches the detector inference internally.
   */
  import { ingestBatch } from '$lib/api_ingest';
  import type { CurationBatchIngestResponse } from '$contracts/ts/curationWire';
  import type { ResolvedIngestConfig } from '$lib/ingest/ingestConfig';
  import { toastStore } from '$stores/toast.svelte';

  interface Props {
    config: ResolvedIngestConfig;
  }
  let { config }: Props = $props();

  let source = $state('batch');
  let pathsText = $state('');
  let submitting = $state(false);
  let result = $state<CurationBatchIngestResponse | null>(null);
  let submitError = $state<string | null>(null);
  let errorKindFilter = $state<string | null>(null);

  function splitLines(text: string): string[] {
    return text
      .split('\n')
      .map((l) => l.trim())
      .filter((l) => l.length > 0);
  }

  const paths = $derived(splitLines(pathsText));
  const overLimit = $derived(paths.length > config.batchMaxItems);

  const failedResults = $derived(
    result ? result.results.filter((r) => r.status === 'failed') : [],
  );
  const notEmbedded = $derived(
    result ? result.results.filter((r) => r.n_not_embedded > 0) : [],
  );
  const detectorFailures = $derived(
    result ? result.results.filter((r) => r.detector_errors.length > 0) : [],
  );
  const errorKindCounts = $derived.by(() => {
    // eslint-disable-next-line svelte/prefer-svelte-reactivity -- local tally map consumed synchronously within this computation, never stored in reactive state
    const counts = new Map<string, number>();
    for (const r of failedResults) {
      const kind = r.error_kind ?? 'unknown';
      counts.set(kind, (counts.get(kind) ?? 0) + 1);
    }
    return [...counts.entries()].sort((a, b) => b[1] - a[1]);
  });
  const visibleFailures = $derived(
    errorKindFilter === null
      ? failedResults
      : failedResults.filter((r) => (r.error_kind ?? 'unknown') === errorKindFilter),
  );

  async function submit(): Promise<void> {
    if (paths.length === 0 || overLimit) return;
    submitting = true;
    submitError = null;
    result = null;
    errorKindFilter = null;
    try {
      result = await ingestBatch({
        items: paths.map((path) => ({ path, source })),
      });
      const text =
        `Batch ingest ${result.status}: ${result.summary.successful} ingested, ` +
        `${result.summary.duplicates} duplicate, ${result.summary.failed} failed`;
      // The served status picks the style: only a full success is a success message.
      if (result.status === 'success') toastStore.success(text);
      else if (result.status === 'partial') toastStore.warn(text);
      else toastStore.error(text);
    } catch (e) {
      submitError = apiErrorText(e);
      toastStore.error(`Batch ingest failed: ${submitError}`);
    } finally {
      submitting = false;
    }
  }
</script>

<div class="space-y-3">
  <div>
    <p class="text-meta text-fg-3">
      Paths must be under one of these folders on the server:
    </p>
    <ul class="mt-1 text-meta text-fg-2">
      {#each config.batchSourceRoots as root (root)}
        <li><code>{root}</code></li>
      {/each}
    </ul>
  </div>

  <div class="flex flex-wrap items-end gap-3">
    <label class="text-meta text-fg-2">
      Source tag
      <input class="input input-sm block" bind:value={source} disabled={submitting} />
    </label>
  </div>

  <label class="block text-meta text-fg-2">
    Image paths (one per line, absolute paths inside the API container)
    <textarea
      class="input block h-24 w-full font-mono text-meta"
      bind:value={pathsText}
      disabled={submitting}></textarea>
  </label>
  {#if overLimit}
    <p class="text-meta text-danger-text">
      {paths.length} paths exceeds this backend's per-request limit of {config.batchMaxItems}
      — split into smaller batches.
    </p>
  {/if}

  <div class="flex gap-2">
    <button
      class="btn btn-sm"
      type="button"
      disabled={submitting || paths.length === 0 || overLimit}
      onclick={() => void submit()}
    >
      {submitting
        ? 'Ingesting…'
        : `Ingest ${paths.length} path${paths.length === 1 ? '' : 's'}`}
    </button>
  </div>

  {#if submitError}
    <p class="text-meta text-danger-text">{submitError}</p>
  {/if}

  {#if result}
    <div class="flex flex-wrap gap-2 text-meta">
      <span class="chip">status {result.status}</span>
      <span class="chip">successful {result.summary.successful}</span>
      <span class="chip">duplicate {result.summary.duplicates}</span>
      <span class="chip">failed {result.summary.failed}</span>
      <span class="chip">crops indexed {result.summary.crops_indexed}</span>
      <span class="chip" data-testid="batch-embedding-totals">
        embedded {result.summary.n_embedded} · not embedded {result.summary
          .n_not_embedded}{#if result.summary.n_embed_failed > 0}
          · encoder failed {result.summary
            .n_embed_failed}{/if}{#if result.summary.n_filtered > 0}
          · filtered out {result.summary.n_filtered}{/if}
      </span>
      {#if result.summary.detector_failures > 0}
        <span
          class="chip border-warn-line text-warn-text"
          data-testid="batch-secondary-failures"
        >
          detector failed {result.summary.detector_failures}
        </span>
      {/if}
    </div>

    {#if notEmbedded.length > 0}
      <ScrollRegion label="Images not embedded" class="max-h-32">
        <ul class="text-meta" data-testid="batch-not-embedded-list">
          {#each notEmbedded as r, i (i)}
            <li class="border-b border-line py-1">
              <code>{r.image_path}</code>
              <span class="text-warn-text">
                — embedded {r.n_embedded} / not embedded {r.n_not_embedded}{#if r.n_embed_failed > 0}
                  ({r.n_embed_failed} encoder failed){/if}
              </span>
            </li>
          {/each}
        </ul>
      </ScrollRegion>
    {/if}

    {#if detectorFailures.length > 0}
      <!-- These images ingested with the boxes of the detectors that did not fail. -->
      <ScrollRegion label="Detector failures" class="max-h-32">
        <ul class="text-meta" data-testid="batch-secondary-list">
          {#each detectorFailures as r, i (i)}
            <li class="border-b border-line py-1">
              <code>{r.image_path}</code>
              {#each r.detector_errors as e (e.detector)}
                <span class="text-warn-text">
                  — detector {e.model} failed: {e.error}
                </span>
              {/each}
            </li>
          {/each}
        </ul>
      </ScrollRegion>
    {/if}

    {#if errorKindCounts.length > 0}
      <div class="flex flex-wrap gap-1 text-meta">
        <button
          class="chip {errorKindFilter === null ? 'bg-accent-soft text-accent-text' : ''}"
          type="button"
          onclick={() => (errorKindFilter = null)}
        >
          all ({failedResults.length})
        </button>
        {#each errorKindCounts as [kind, count] (kind)}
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
      <ScrollRegion label="Failed images" class="max-h-48">
        <ul class="text-meta">
          {#each visibleFailures as r, i (i)}
            <li class="border-b border-line py-1">
              <code>{r.image_path}</code>
              {#if r.error_kind}
                <span class="text-fg-3"> [{r.error_kind}]</span>
              {/if}
              {#if r.error}
                <span class="text-danger-text"> — {r.error}</span>
              {/if}
            </li>
          {/each}
        </ul>
      </ScrollRegion>
    {/if}
  {/if}
</div>
