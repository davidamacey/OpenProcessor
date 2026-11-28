<script lang="ts">
  /**
   * One of the two lists of the training-set section: "In the training set" (act: ignore all
   * matching, recorded with the reason `left_out_of_training`) or "Left out by you" (act: restore
   * all matching). The list and the act read the same filter from `trainingSetFilter`. It
   * registers no key action: the global Z belongs to the screen that owns it.
   */
  import { untrack } from 'svelte';
  import { infiniteScroll } from '$lib/actions/infiniteScroll';
  import CropResultGrid from '$lib/components/CropResultGrid.svelte';
  import HiddenItemsNote from '$components/itemFilter/HiddenItemsNote.svelte';
  import SelectionActionDialog from '$components/itemFilter/SelectionActionDialog.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Button from '$components/ui/Button.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { createMatchingItems } from '$lib/itemFilter/matchingItems.svelte';
  import { createSelectionActionController } from '$lib/itemFilter/selectionActionController.svelte';
  import { createSelection } from '$lib/selection.svelte';
  import {
    LEFT_OUT_REASON,
    trainingSetFilter,
    type TrainingSetMode,
  } from '$lib/export/trainingSetFilter';
  import type { UndoEntry } from '$lib/types';

  interface Props {
    mode: TrainingSetMode;
    /** The served ids of the chosen detector; empty for every detector. */
    detectorIds: () => string[];
    /** An ignore or restore landed; the entry is its undo (null when nothing was written). */
    onchanged: (entry: UndoEntry | null) => void;
  }
  let { mode, detectorIds, onchanged }: Props = $props();

  const IN = $derived(mode === 'in');
  const spec = $derived(
    IN
      ? {
          title: 'In the training set',
          help: 'Objects an export would write.',
          act: 'Ignore all matching',
          icon: 'eye-off' as const,
          empty: 'Nothing is in the training set',
          emptyWhy: 'No object of this choice would be written by an export.',
          action: 'exclude' as const,
        }
      : {
          title: 'Left out by you',
          help: 'Objects you took out of the training set. Restoring puts them back.',
          act: 'Restore all matching',
          icon: 'undo-2' as const,
          empty: 'You have not left anything out',
          emptyWhy: 'Objects you ignore from the list above appear here.',
          action: 'unexclude' as const,
        },
  );

  const filter = $derived(trainingSetFilter(mode, detectorIds()));
  const matching = createMatchingItems(() => filter.query);
  const pager = matching.pager;
  const sel = createSelection({ plainClick: 'replace' });
  const actions = createSelectionActionController(() => filter.selection);
  // The mode is fixed for the life of a list: the section mounts one list per mode.
  untrack(() => {
    if (mode === 'in') actions.reason = LEFT_OUT_REASON;
  });

  const queryKey = $derived(JSON.stringify(filter.query));
  $effect(() => {
    void queryKey;
    untrack(() => {
      sel.clear();
      void pager.loadFirst();
    });
  });

  /** Read the list again (after a save, an act or an undo). */
  export function reload(): Promise<void> {
    return pager.loadFirst();
  }

  function applied(): void {
    onchanged(actions.lastUndo);
  }
</script>

<section class="flex flex-col gap-2" data-testid="training-set-list-{mode}">
  <div class="flex flex-wrap items-end justify-between gap-x-4 gap-y-1">
    <div class="min-w-0">
      <h3 class="text-body font-semibold text-fg-1">{spec.title}</h3>
      <p class="text-meta text-fg-3">{spec.help}</p>
    </div>
    <Button
      icon={spec.icon}
      data-testid="training-set-act-{mode}"
      disabled={pager.loading || pager.items.length === 0}
      title={pager.items.length === 0 && !pager.loading
        ? 'There is nothing in this list to act on.'
        : undefined}
      onclick={() => void actions.open(spec.action)}
    >
      {spec.act}
    </Button>
  </div>

  <p class="text-meta text-fg-2" data-testid="training-set-total-{mode}">
    <strong class="text-fg-1 tabular-nums">{pager.totalText}</strong>
    object{pager.total === 1 ? '' : 's'}
    <HiddenItemsNote hidden={matching.hidden} />
  </p>

  {#if pager.loading && pager.items.length === 0}
    <Skeleton lines={4} />
  {:else if pager.error}
    <ErrorState
      title="The list could not be read"
      message={pager.error}
      onretry={() => void pager.loadFirst()}
    />
  {:else if pager.items.length === 0}
    <EmptyState title={spec.empty} description={spec.emptyWhy} />
  {:else}
    <div class="max-h-96 overflow-y-auto" data-testid="training-set-grid-{mode}">
      <CropResultGrid items={pager.items} {sel} />
      <div
        use:infiniteScroll={{
          onload: () => pager.loadMore(),
          disabled: !pager.hasMore || pager.loading || pager.loadingMore,
        }}
        class="h-1"
        aria-hidden="true"
      ></div>
    </div>
  {/if}
</section>

<SelectionActionDialog controller={actions} onapplied={applied} />
