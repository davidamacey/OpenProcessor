<script lang="ts">
  /**
   * The stages new photos go through, in the Ingest rail: the project's Processing choice as
   * served, less the stages the run being set up skips. A skipped stage and the stages the
   * server says need it (`needed_by`, followed through the served rows) are drawn as left out;
   * the choice itself is not changed here. When the choice cannot be read, nothing is drawn.
   */
  import { resolve } from '$app/paths';
  import Card from '$components/ui/Card.svelte';
  import type { StageRow } from '$contracts/ts/curationWire';
  import { getProcessing } from '$lib/api_processing';
  import { projectHref } from '$lib/projectPaths';
  import type { StageName } from '$lib/processing/skipStages';

  let { skipped = [] }: { skipped?: StageName[] } = $props();

  let rows = $state.raw<StageRow[]>([]);

  $effect(() => {
    const ctrl = new AbortController();
    // `getProcessing` throws at once when no project is open; that too leaves the card out.
    Promise.resolve()
      .then(() => getProcessing(ctrl.signal))
      .then((view) => (rows = view.stage_rows.filter((r) => r.on)))
      .catch(() => (rows = []));
    return () => ctrl.abort();
  });

  /** The skipped stages and, by the served `needed_by` of each, the ones that go with them. */
  const leftOut = $derived.by(() => {
    const out: string[] = [];
    const queue: string[] = [...skipped];
    while (queue.length > 0) {
      const stage = queue.pop()!;
      if (out.includes(stage)) continue;
      out.push(stage);
      queue.push(...(rows.find((r) => r.stage === stage)?.needed_by ?? []));
    }
    return out;
  });

  function pageHref(): string | null {
    try {
      return projectHref('/settings/processing');
    } catch {
      return null;
    }
  }
</script>

{#if rows.length > 0}
  <Card data-testid="ingest-rail-stages">
    <div class="flex flex-col gap-2 text-meta">
      <div class="flex items-baseline justify-between gap-2">
        <h3 class="text-body font-semibold text-fg-1">Stages</h3>
        {#if pageHref()}
          <a class="link" href={resolve(pageHref() as '/')}>Processing</a>
        {/if}
      </div>
      <ul class="flex flex-wrap gap-1">
        {#each rows as row (row.stage)}
          {@const off = leftOut.includes(row.stage)}
          <li
            class="chip {off ? 'text-fg-3 line-through' : ''}"
            data-testid="rail-stage-{row.stage}"
            data-skipped={off}
          >
            {row.label}
          </li>
        {/each}
      </ul>
      {#if leftOut.length > 0}
        <p class="text-fg-3" data-testid="rail-stages-skipped">
          This run leaves out the crossed-out stages.
        </p>
      {/if}
    </div>
  </Card>
{/if}
