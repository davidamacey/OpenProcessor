<script lang="ts">
  /**
   * The training set on the export page: one switch per detector, the count an export would
   * write, a Detector control that narrows the two lists, the lists "In the training set" and
   * "Left out by you", and one Undo for the last remove or restore made here. The global undo
   * stack is shared by every screen, so Undo here undoes this section's own last act and never
   * another screen's. A save, an act or an undo reloads the lists and refreshes the page.
   */
  import { onMount, untrack } from 'svelte';
  import TrainingSetList from './TrainingSetList.svelte';
  import TrainingSetPanel from './TrainingSetPanel.svelte';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Section from '$components/ui/Section.svelte';
  import { createTrainingSetController } from '$lib/export/trainingSetController.svelte';
  import { LEFT_OUT_REASON } from '$lib/export/trainingSetFilter';
  import { formatCount } from '$lib/format/count';
  import type { UndoEntry } from '$lib/types';
  import type { ExportStatus } from '$lib/types_export';
  import { excludeReasonsStore } from '$stores/excludeReasons.svelte';
  import { undoStore } from '$stores/undo.svelte';

  interface Props {
    exportState: ExportStatus | null;
    /** The page reloads its numbers. */
    onchanged: () => Promise<void>;
  }
  let { exportState, onchanged }: Props = $props();

  const ts = createTrainingSetController();
  let inList = $state<TrainingSetList>();
  let outList = $state<TrainingSetList>();
  // raw: the store matches an entry by identity, which a deep proxy would break
  let lastEntry = $state.raw<UndoEntry | null>(null);
  let undoing = $state(false);
  let detector = $state('');

  onMount(() => {
    void excludeReasonsStore.init();
  });

  // The page's numbers changed (a refresh, an export): the per-detector counts did too.
  $effect(() => {
    void exportState;
    untrack(() => void ts.load());
  });

  const detectors = $derived(ts.data?.detectors ?? []);
  const options = $derived(detectors.filter((d) => d.in_training_set));
  const chosen = $derived(options.some((d) => d.id === detector) ? detector : '');
  const hasObjects = $derived(detectors.some((d) => d.n_objects > 0));
  const reasonOffered = $derived(
    excludeReasonsStore.reasons.some((r) => r.id === LEFT_OUT_REASON),
  );
  const showLists = $derived(ts.phase === 'ready' && hasObjects);

  const countLine = $derived(
    exportState?.n_objects == null
      ? null
      : `${exportState.n_objects_capped ? 'At least ' : ''}${formatCount(exportState.n_objects)} objects would be written by an export`,
  );
  const canUndo = $derived(
    lastEntry != null && undoStore.stack.some((e) => e === lastEntry),
  );

  async function refresh(): Promise<void> {
    await Promise.all([inList?.reload(), outList?.reload(), onchanged()]);
  }

  function acted(entry: UndoEntry | null): void {
    if (entry) lastEntry = entry;
    void refresh();
  }

  async function undo(): Promise<void> {
    if (!lastEntry || undoing) return;
    undoing = true;
    try {
      await undoStore.undoEntry(lastEntry);
      lastEntry = null;
      await refresh();
    } finally {
      undoing = false;
    }
  }
</script>

<Section
  title="Training set"
  description="Choose which objects found by which detector an export uses, and take single objects out or put them back."
>
  <div class="flex flex-col gap-4" data-testid="training-set-section">
    <TrainingSetPanel ctl={ts} onchanged={() => void refresh()} />

    {#if countLine}
      <p class="text-body text-fg-1 tabular-nums" data-testid="training-set-count">
        {countLine}
      </p>
    {/if}

    {#if showLists && excludeReasonsStore.loaded && !reasonOffered}
      <ErrorState
        title="Leaving objects out is not available"
        message="The server did not offer the reason that leaves an object out of the training set."
      />
    {:else if showLists}
      <div class="flex flex-wrap items-end gap-3">
        <label class="flex flex-col gap-1 text-meta text-fg-2">
          Detector
          <select
            class="select-sm"
            data-testid="training-set-detector"
            value={chosen}
            onchange={(e) => (detector = e.currentTarget.value)}
          >
            <option value="">Every detector in the training set</option>
            {#each options as d (d.id)}
              <option value={d.id}>{d.label}</option>
            {/each}
          </select>
        </label>
        <Button
          icon="undo-2"
          loading={undoing}
          disabled={!canUndo}
          disabledReason="There is nothing to undo from this page yet."
          title="Undo the last remove or restore on this page"
          data-testid="training-set-undo"
          onclick={() => void undo()}
        >
          Undo
        </Button>
      </div>
      <div class="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <TrainingSetList
          bind:this={inList}
          mode="in"
          detectorIds={() => (chosen ? [chosen] : [])}
          onchanged={acted}
        />
        <TrainingSetList
          bind:this={outList}
          mode="out"
          detectorIds={() => (chosen ? [chosen] : [])}
          onchanged={acted}
        />
      </div>
    {/if}
  </div>
</Section>
