<script lang="ts">
  /** /export's confirm modal for freezing the test holdout. */
  import Modal from '$components/Modal.svelte';
  import NearDupStalePanel from '$components/export/NearDupStalePanel.svelte';
  import { plural } from '$lib/format/plural';
  import type { FreezeHoldoutController } from '$lib/export/freezeHoldoutController.svelte';

  interface Props {
    freeze: FreezeHoldoutController;
  }

  let { freeze }: Props = $props();
</script>

<!-- Freeze test holdout modal -->
{#if freeze.freezeOpen}
  <Modal label="Freeze test holdout" onclose={freeze.closeFreeze}>
    <h3 class="mb-2 text-title font-semibold">
      {freeze.freezeForce ? 'Refreeze test holdout' : 'Freeze test holdout'}
    </h3>
    <div
      class="mb-3 rounded border border-warn/40 bg-warn/10 px-3 py-2 text-meta text-warn-text"
      data-testid="freeze-warning"
    >
      {#if freeze.freezeForce}
        A test set already exists. Refreezing adds a per-class sample of the objects
        validated since the last freeze; objects already frozen stay in the test set. It
        is recorded as a new freeze, and runs trained before it were scored on the smaller
        set.
      {:else}
        Sets aside a sample of the validated objects of each class as the test set. They
        are never used for training. The same objects are picked every time, and you can
        add newly validated objects to the set later.
      {/if}
    </div>
    <NearDupStalePanel refresh={freeze.nearDup} />
    <label class="mb-3 block text-body">
      <span class="mb-1 block text-fg-2">Percent of validated objects</span>
      <span class="mb-1 block text-meta text-fg-3" data-testid="freeze-percent-help">
        The share of each class's validated objects to set aside, from 1 to 50 percent.
      </span>
      <input
        type="number"
        min="1"
        max="50"
        bind:value={freeze.freezePercent}
        class="input w-full"
      />
    </label>
    <div class="mb-3 text-body" aria-live="polite" data-testid="freeze-preview">
      {#if freeze.preview}
        <p class="font-semibold text-fg-1">
          {freeze.preview.n_photos_moved.toLocaleString()} of
          {plural(freeze.preview.n_photos_total, 'photo')} will move to the test set.
        </p>
        <p class="text-meta text-fg-2">
          {plural(freeze.preview.n_frozen, 'object')} in the test set, at least {freeze
            .preview.min_per_class} of each class where it has them. A photo with one of them
          moves with all its objects, so none of it is used for training.
        </p>
      {:else if freeze.previewError}
        <p class="text-danger-text">{freeze.previewError}</p>
      {:else if freeze.nearDup.stale.length === 0}
        <p class="text-meta text-fg-3">Counting the photos that would move…</p>
      {/if}
    </div>
    <div class="flex justify-end gap-2">
      <button
        type="button"
        class="btn"
        onclick={freeze.closeFreeze}
        disabled={freeze.freezeBusy}
      >
        Cancel
      </button>
      <button
        type="button"
        class="btn btn-primary"
        onclick={() => void freeze.submitFreeze()}
        disabled={freeze.freezeBusy || !freeze.preview}
      >
        {freeze.freezeBusy ? 'Freezing…' : freeze.freezeForce ? 'Refreeze' : 'Freeze'}
      </button>
    </div>
  </Modal>
{/if}
