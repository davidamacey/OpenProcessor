<script lang="ts">
  /**
   * What a rule covers and what is still open: the served counts, the last sweep and its
   * result, and the audit of earlier runs (counts only). It never calls the rule finished while
   * photos wait for processing: the waiting count is shown first when it is not zero.
   */
  import Disclosure from '$components/ui/Disclosure.svelte';
  import DataTable, { type Column } from '$components/ui/DataTable.svelte';
  import type { AuditRow, ExclusionCoverage } from '$contracts/ts/libraryWire';
  import { exclusionWords } from '$lib/components/library/exclusions/exclusionWords.svelte';
  import { formatCount } from '$lib/format/count';
  import { formatInstant } from '$lib/format/date';
  import { plural } from '$lib/format/plural';
  import { humanizeId } from '$lib/humanizeId';

  interface Props {
    coverage: ExclusionCoverage;
  }
  let { coverage }: Props = $props();

  const when = formatInstant;
  const stateLabel = (state: string | null): string =>
    state === null ? 'Not run yet' : exclusionWords.sweepState(state);
  $effect(() => {
    void exclusionWords.ensure();
  });

  const FACTS = $derived<[string, number | null][]>([
    ['Photos left out', coverage.n_excluded],
    ['Photos to review', coverage.n_candidates],
    ['Photos reviewed', coverage.n_reviewed],
  ]);

  const columns: Column<AuditRow>[] = [
    { id: 'run_at', label: 'Run', value: (r) => r.run_at },
    {
      id: 'excluded',
      label: 'Left out',
      numeric: true,
      value: (r) => r.n_photos_excluded,
    },
    {
      id: 'candidates',
      label: 'To review',
      numeric: true,
      value: (r) => r.n_candidates,
    },
    { id: 'reviewed', label: 'Reviewed', numeric: true, value: (r) => r.n_reviewed },
    {
      id: 'waiting',
      label: 'Not processed',
      numeric: true,
      value: (r) => r.n_pending_faces,
    },
    { id: 'state', label: 'Result', value: (r) => r.sweep_state },
  ];
</script>

<div data-testid="coverage">
  {#if coverage.n_waiting_faces != null && coverage.n_waiting_faces > 0}
    <p
      class="mb-3 rounded-card border border-warn-line bg-warn-soft p-3 text-body text-warn-text"
      role="status"
      data-testid="coverage-waiting"
    >
      {plural(coverage.n_waiting_faces, 'photo')}
      {coverage.n_waiting_faces === 1 ? 'is' : 'are'} not processed yet, so this rule has not
      judged
      {coverage.n_waiting_faces === 1 ? 'it' : 'them'}. It is not finished until they are.
    </p>
  {/if}
  {#if coverage.waiting_note}
    <p
      class="mb-3 rounded-card border border-warn-line bg-warn-soft p-3 text-body text-warn-text"
      role="status"
      data-testid="coverage-waiting-note"
    >
      {coverage.waiting_note}
    </p>
  {/if}
  {#if coverage.identity_note}
    <p
      class="mb-3 rounded-card border border-warn-line bg-warn-soft p-3 text-body text-warn-text"
      role="status"
      data-testid="coverage-identity-note"
    >
      {coverage.identity_note}
    </p>
  {/if}
  <dl class="grid grid-cols-1 gap-3 sm:grid-cols-3" data-testid="coverage-facts">
    {#each FACTS as [label, n] (label)}
      <div class="surface p-3">
        <dt class="text-meta text-fg-3">{label}</dt>
        <dd class="text-kpi font-semibold text-fg-1 tabular-nums">
          {formatCount(n)}
        </dd>
      </div>
    {/each}
  </dl>
  <p class="mt-3 text-body text-fg-2" data-testid="coverage-sweep">
    Last search for more photos:
    {#if coverage.last_sweep_at}
      {when(coverage.last_sweep_at)}, {stateLabel(
        coverage.last_sweep_state,
      ).toLowerCase()}
    {:else}
      {stateLabel(null).toLowerCase()}
    {/if}
  </p>
  {#if Object.keys(coverage.thresholds).length > 0}
    <Disclosure class="mt-2 text-body text-fg-2" summaryClass="min-h-6 max-md:min-h-11">
      {#snippet summary()}How strict the match is{/snippet}
      <dl
        class="mt-1 grid max-w-sm grid-cols-[1fr_auto] gap-x-6"
        data-testid="coverage-thresholds"
      >
        {#each Object.entries(coverage.thresholds) as [name, value] (name)}
          <dt>{humanizeId(name)}</dt>
          <dd class="text-right tabular-nums">{value}</dd>
        {/each}
      </dl>
    </Disclosure>
  {/if}
  {#if coverage.audit.length > 0}
    <h3 class="mt-4 mb-2 text-body font-semibold text-fg-1">Earlier runs</h3>
    <DataTable
      label="Earlier runs of this rule"
      {columns}
      rows={coverage.audit}
      rowKey={(r) => r.run_at}
      initialSort={{ column: 'run_at', dir: 'desc' }}
      maxHeightClass="max-h-72"
    >
      {#snippet cell(row, col)}
        {#if col.id === 'run_at'}<span class="whitespace-nowrap">{when(row.run_at)}</span>
        {:else if col.id === 'excluded'}{row.n_photos_excluded.toLocaleString()}
        {:else if col.id === 'candidates'}{row.n_candidates.toLocaleString()}
        {:else if col.id === 'reviewed'}{row.n_reviewed.toLocaleString()}
        {:else if col.id === 'waiting'}{row.n_pending_faces.toLocaleString()}
        {:else}{stateLabel(row.sweep_state)}{/if}
      {/snippet}
    </DataTable>
  {/if}
</div>
