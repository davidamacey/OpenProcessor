<script lang="ts">
  /**
   * One row per detector: whether its objects are in the training set (saved at once), and how
   * many objects and labelled objects it holds. Two versions of one model are two rows. Every
   * name, count and sentence is served; the checkbox sends back the served ids.
   */
  import CopyId from '$components/ui/CopyId.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Button from '$components/ui/Button.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { formatCount } from '$lib/format/count';
  import type { TrainingSetController } from '$lib/export/trainingSetController.svelte';

  interface Props {
    ctl: TrainingSetController;
    /** After a save or a re-read changed the choice. */
    onchanged: () => void;
  }
  let { ctl, onchanged }: Props = $props();

  async function toggle(id: string, included: boolean, box: HTMLInputElement) {
    const saved = await ctl.setIncluded(id, included);
    if (saved) onchanged();
    else box.checked = !included;
  }

  async function reload() {
    await ctl.load();
    onchanged();
  }

  const plus = (capped: boolean) => (capped ? '+' : '');
</script>

<div class="flex flex-col gap-2" data-testid="training-set-panel">
  {#if ctl.phase === 'loading'}
    <Skeleton lines={3} />
  {:else if ctl.phase === 'error'}
    <ErrorState
      title="The training set could not be read"
      message={ctl.error ?? undefined}
      onretry={() => void ctl.load()}
    />
  {:else if ctl.data && ctl.data.detectors.length === 0}
    <EmptyState
      title="No detector has objects yet"
      description="Add photos and run a detector: each detector then gets a switch here."
    />
  {:else if ctl.data}
    <ul
      class="flex flex-col divide-y divide-line surface"
      data-testid="training-set-rows"
    >
      {#each ctl.data.detectors as d (d.id)}
        <li
          class="flex flex-wrap items-center gap-x-4 gap-y-1 px-3 py-2 text-body"
          data-testid="training-set-row"
        >
          <span class="flex min-w-0 grow items-center gap-1">
            <span class="min-w-0 truncate font-medium text-fg-1" title={d.label}>
              {d.label}
            </span>
            <CopyId what="Detector id" value={d.id} />
          </span>
          <span
            class="text-meta text-fg-2 tabular-nums"
            title={d.counts_capped ? 'Counted up to a limit: there are more.' : undefined}
            data-testid="training-set-counts"
          >
            {formatCount(d.n_objects)}{plus(d.counts_capped)} objects, {formatCount(
              d.n_labelled,
            )}{plus(d.counts_capped)} labelled
          </span>
          <label
            class="flex min-h-6 touch:min-h-11 items-center gap-2 text-meta text-fg-1"
          >
            <input
              type="checkbox"
              data-testid="training-set-switch"
              aria-label={`${d.label}: in the training set`}
              checked={d.in_training_set}
              disabled={ctl.savingId != null}
              onchange={(e) =>
                void toggle(d.id, e.currentTarget.checked, e.currentTarget)}
            />
            <span>In the training set</span>
          </label>
        </li>
      {/each}
    </ul>
    <p
      class="min-h-5 text-meta text-fg-2"
      role="status"
      data-testid="training-set-status"
    >
      {#if ctl.savingId != null}
        Saving…
      {:else if ctl.saved}
        <Icon name="check" size={14} class="mr-1 -mt-0.5 inline-block" />Saved
      {/if}
    </p>
    {#if ctl.saveError}
      <p class="text-meta text-danger-text" role="alert" data-testid="training-set-error">
        {ctl.saveError}
      </p>
    {/if}
    {#if ctl.conflict}
      <div
        class="flex flex-col gap-2 rounded border border-warn/40 bg-warn/10 p-2 text-meta text-warn-text"
        data-testid="training-set-conflict"
      >
        <p>{ctl.conflict}</p>
        <div>
          <Button icon="refresh-cw" onclick={() => void reload()}>Reload</Button>
        </div>
      </div>
    {/if}
  {/if}
</div>
