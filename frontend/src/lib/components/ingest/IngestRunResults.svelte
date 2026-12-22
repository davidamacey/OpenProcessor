<script lang="ts" module>
  import type { IngestResultKind } from '$lib/ingest/ingestResults.svelte';

  export interface IngestResultTab {
    kind: IngestResultKind;
    label: string;
  }

  /** The tabs in order; without the curation detail the labels speak of photos. */
  export function resultTabs(internals: boolean): IngestResultTab[] {
    return [
      { kind: 'failed', label: 'Failed' },
      { kind: 'not_sent', label: 'Not sent' },
      { kind: 'duplicate', label: 'Duplicate' },
      { kind: 'ingested', label: internals ? 'Ingested' : 'Added' },
      { kind: 'skipped', label: internals ? 'Skipped' : 'Already there' },
    ];
  }
</script>

<script lang="ts">
  /**
   * The per-file results of an upload run: one tab per outcome, the Failed tab's `error_kind`
   * filter, 100 rows a page, and the CSV download.
   */
  import ScrollRegion from '$components/ui/ScrollRegion.svelte';
  import type { IngestResults } from '$lib/ingest/ingestResults.svelte';

  interface Props {
    results: IngestResults;
    /** Show the curation detail (vector counts per file). */
    internals: boolean;
    activeTab: IngestResultKind;
  }
  let { results, internals, activeTab = $bindable() }: Props = $props();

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

  // "Not sent" is only a tab when a run left files behind.
  const tabs = $derived(
    resultTabs(internals).filter(
      (t) => t.kind !== 'not_sent' || results.countOf('not_sent') > 0,
    ),
  );
  const filtered = $derived(activeTab === 'failed' && errorKindFilter !== null);
  const shownCount = $derived(
    filtered ? results.countOfErrorKind(errorKindFilter!) : results.countOf(activeTab),
  );

  function turnPage(by: number): void {
    pageOffset = {
      ...pageOffset,
      [activeTab]: Math.max(0, pageOffset[activeTab] + by),
    };
  }

  function downloadCsv(): void {
    const blob = new Blob([results.toCsv()], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'ingest-results.csv';
    a.click();
    URL.revokeObjectURL(url);
  }
</script>

<div>
  <div class="flex flex-wrap items-center gap-1 border-b border-line text-meta">
    {#each tabs as t (t.kind)}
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
        {t.label} ({results.countOf(t.kind)})
      </button>
    {/each}
    <span class="grow"></span>
    <button class="btn btn-sm mb-1" type="button" onclick={downloadCsv}>
      Download CSV
    </button>
  </div>

  {#if activeTab === 'failed' && results.errorKindCounts().length > 0}
    <!-- BA-7: group/filter Failed by the served error_kind. -->
    <div class="flex flex-wrap gap-1 border-b border-line py-2 text-meta">
      <button
        class="chip {errorKindFilter === null ? 'bg-accent-soft text-accent-text' : ''}"
        type="button"
        onclick={() => (errorKindFilter = null)}
      >
        all ({results.countOf('failed')})
      </button>
      {#each results.errorKindCounts() as [kind, count] (kind)}
        <button
          class="chip {errorKindFilter === kind ? 'bg-accent-soft text-accent-text' : ''}"
          type="button"
          onclick={() => (errorKindFilter = kind)}
        >
          {kind} ({count})
        </button>
      {/each}
    </div>
  {/if}

  {#if internals && activeTab === 'ingested' && results.countNotEmbedded() > 0}
    <div class="flex gap-1 border-b border-line py-2 text-meta">
      <button
        class="chip border-warn-line text-warn-text {notEmbeddedOnly
          ? 'bg-warn-soft'
          : ''}"
        type="button"
        data-testid="ingest-not-embedded-chip"
        onclick={() => (notEmbeddedOnly = !notEmbeddedOnly)}
      >
        not embedded ({results.countNotEmbedded()})
      </button>
    </div>
  {/if}
  <ScrollRegion label="Ingest results" class="max-h-64">
    <ul class="text-meta">
      {#each results.page(activeTab, pageOffset[activeTab], PAGE_SIZE, filtered ? errorKindFilter! : undefined, activeTab === 'ingested' && notEmbeddedOnly) as [id, r] (id)}
        <li class="border-b border-line py-1 break-words">
          <code>{r.identifier}</code>
          {#if r.error_kind}
            <span class="text-fg-3"> [{r.error_kind}]</span>
          {/if}
          {#if r.error}
            <span class="text-danger-text"> — {r.error}</span>
          {/if}
          {#if internals && (r.n_embedded != null || r.n_not_embedded)}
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
  {#if shownCount > PAGE_SIZE}
    <div class="flex justify-between text-meta">
      <button
        class="btn btn-sm"
        type="button"
        disabled={pageOffset[activeTab] === 0}
        onclick={() => turnPage(-PAGE_SIZE)}
      >
        Prev
      </button>
      <button
        class="btn btn-sm"
        type="button"
        disabled={pageOffset[activeTab] + PAGE_SIZE >= shownCount}
        onclick={() => turnPage(PAGE_SIZE)}
      >
        Next
      </button>
    </div>
  {/if}
</div>
