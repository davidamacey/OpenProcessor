<script lang="ts">
  /** /export's test-holdout status card: frozen totals and the
   *  server-flagged deficient classes, or the Freeze action. */
  import type { ExportRow } from '$lib/export/exportDatasetRows';
  import type { TestHoldoutStats } from '$lib/types_export';

  interface Props {
    holdout: TestHoldoutStats | null;
    rows: ExportRow[];
    onFreeze: (opts?: { refreeze?: boolean }) => void;
  }

  let { holdout, rows, onFreeze }: Props = $props();

  const totalTestCrops = $derived(holdout?.total ?? 0);
  const testFrozen = $derived(totalTestCrops > 0);
  const classCount = $derived(holdout?.by_class?.length ?? 0);
  // Server-flagged deficient classes (`{API_PREFIX}/test_holdout/stats`'s
  // per-bucket `deficient`, falling back to the served `min_test_per_class`
  // when a bucket omits the flag) — never a hardcoded "< 5".
  const deficientClassCount = $derived(rows.filter((r) => r.testDeficient).length);
</script>

<!-- Test holdout status card -->
<section class="surface p-4">
  <header class="mb-2 flex flex-wrap items-center gap-3">
    <h2 class="text-body font-semibold text-fg-2">Test holdout</h2>
    <span class="text-meta text-fg-3">
      The test set is a group of checked objects kept back so training never sees them. A
      red badge marks a class with fewer than {holdout?.min_test_per_class ?? '…'} of them.
      A class with no checked objects has none and is not marked.
    </span>
    <span class="grow"></span>
    {#if !testFrozen}
      <button class="btn" type="button" onclick={() => onFreeze()}>
        Freeze test set
      </button>
    {:else}
      <span
        class="rounded-md border border-success/40 bg-success/10 px-2 py-1 text-meta text-success-text"
      >
        frozen — {totalTestCrops.toLocaleString()} objects
      </span>
      <button
        class="btn"
        type="button"
        data-testid="refreeze-test-set"
        title="Add objects validated since the last freeze to the test set"
        onclick={() => onFreeze({ refreeze: true })}
      >
        Refreeze test set
      </button>
    {/if}
  </header>
  {#if testFrozen}
    <div class="flex flex-wrap items-center gap-3 text-meta">
      <span class="text-fg-2">
        {totalTestCrops.toLocaleString()} test objects across
        {classCount}
        {classCount === 1 ? 'class' : 'classes'}.
      </span>
      {#if deficientClassCount > 0}
        <span
          class="rounded-md border border-danger/40 bg-danger/10 px-2 py-0.5 text-danger-text"
        >
          {deficientClassCount} class{deficientClassCount === 1 ? '' : 'es'} below {holdout?.min_test_per_class ??
            '…'} test objects
        </span>
      {/if}
    </div>
  {:else}
    <p class="text-meta text-fg-3">
      The test set is not frozen yet. It can be frozen only once for each dataset version.
    </p>
  {/if}
</section>
