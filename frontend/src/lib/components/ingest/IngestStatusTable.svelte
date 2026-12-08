<script lang="ts">
  import { apiErrorText } from '$lib/api_errors';
  /**
   * The `by_source` ingest status table plus `total` and `by_day`
   * (Ingest UI plan §A.2).
   * Refreshes every 10s while the page is visible, plus once whenever
   * `refreshToken` changes (the run panel bumps it, debounced, after
   * each completed chunk).
   */
  import { onDestroy, onMount } from 'svelte';
  import { getIngestStatus } from '$lib/api_ingest';
  import { humanizeId } from '$lib/humanizeId';
  import type { IngestStatusResponse } from '$contracts/ts/curationWire';

  interface Props {
    /** Bump this (e.g. a counter) to trigger an out-of-band refresh. */
    refreshToken?: number;
  }
  let { refreshToken = 0 }: Props = $props();

  let status = $state<IngestStatusResponse | null>(null);
  let error = $state<string | null>(null);
  let intervalId: ReturnType<typeof setInterval> | undefined;

  async function load(): Promise<void> {
    try {
      status = await getIngestStatus();
      error = null;
    } catch (e) {
      error = apiErrorText(e);
    }
  }

  function onVisibilityChange(): void {
    if (document.visibilityState === 'visible') void load();
  }

  // The first read is the refreshToken effect below (it also runs on mount).
  onMount(() => {
    intervalId = setInterval(() => {
      if (document.visibilityState === 'visible') void load();
    }, 10_000);
    document.addEventListener('visibilitychange', onVisibilityChange);
  });

  onDestroy(() => {
    if (intervalId) clearInterval(intervalId);
    document.removeEventListener('visibilitychange', onVisibilityChange);
  });

  $effect(() => {
    void refreshToken;
    void load();
  });
</script>

<div>
  <h3 class="mb-2 text-body font-semibold text-fg-1">Ingest status</h3>
  {#if error}
    <p class="text-meta text-danger-text">Ingest status unavailable: {error}</p>
  {:else if !status}
    <p class="text-meta text-fg-3">Loading…</p>
  {:else}
    <p class="mb-2 text-meta text-fg-2">
      Total images:
      <span class="text-fg-1 tabular-nums" data-testid="ingest-status-total">
        {status.total}
      </span>
    </p>
    {#if status.by_source.length === 0}
      {#if status.note}
        <p class="text-meta text-fg-3" data-testid="ingest-status-note">{status.note}</p>
      {/if}
    {:else}
      <table class="w-full text-meta">
        <thead>
          <tr class="text-left text-fg-3">
            <th class="pb-1 font-normal">Source</th>
            <th class="pb-1 font-normal">Images</th>
          </tr>
        </thead>
        <tbody>
          {#each status.by_source as bucket (bucket.key)}
            <tr class="border-t border-line">
              <td class="py-1 text-fg-2" title={bucket.key}>{humanizeId(bucket.key)}</td>
              <td class="py-1 text-fg-2 tabular-nums">{bucket.doc_count}</td>
            </tr>
          {/each}
        </tbody>
      </table>
    {/if}
  {/if}
</div>
