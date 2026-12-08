<script lang="ts">
  import Modal from '$components/Modal.svelte';
  import type { MergeClassesController } from '$lib/classes/mergeClassesController.svelte';
  import type { RegistryClass } from '$lib/types_classes';

  let {
    m,
    allClasses,
    busy,
  }: {
    m: MergeClassesController;
    allClasses: RegistryClass[];
    busy: boolean;
  } = $props();
</script>

<!-- Merge modal -->
{#if m.mergeOpen}
  <Modal label="Merge classes" onclose={m.closeMerge}>
    <h3 class="mb-3 text-title font-semibold">Merge classes</h3>
    <p class="mb-3 text-meta text-fg-2">
      The source class is marked deprecated, and all of its objects are relabelled to the
      target.
    </p>

    <label class="mb-3 block text-body">
      <span class="mb-1 block text-fg-2">Source (will be merged away)</span>
      <select
        bind:value={m.mergeSourceId}
        class="w-full rounded-md border border-line-strong bg-surface-1 px-2 py-1.5 text-body focus:border-accent focus:outline-none"
      >
        <option value={null}>— pick source —</option>
        {#each allClasses.filter((c) => !c.deprecated) as c (c.id)}
          <option value={c.id}>{c.display_name} ({c.validated_count ?? 0})</option>
        {/each}
      </select>
    </label>

    <label class="mb-3 block text-body">
      <span class="mb-1 block text-fg-2">Target (kept)</span>
      <select
        bind:value={m.mergeTargetId}
        class="w-full rounded-md border border-line-strong bg-surface-1 px-2 py-1.5 text-body focus:border-accent focus:outline-none"
      >
        <option value={null}>— pick target —</option>
        {#each allClasses.filter((c) => !c.deprecated && c.id !== m.mergeSourceId) as c (c.id)}
          <option value={c.id}>{c.display_name} ({c.validated_count ?? 0})</option>
        {/each}
      </select>
    </label>

    {#if m.mergeSource && m.mergeTarget}
      {#if m.mergePreviewBusy}
        <div class="mb-3 text-meta text-fg-3">Checking impact…</div>
      {:else if m.mergePreviewError}
        <div
          class="mb-3 rounded border border-danger/40 bg-danger/10 px-3 py-2 text-meta text-danger-text"
        >
          Preview failed: {m.mergePreviewError}
        </div>
      {:else if m.mergePreview}
        <div
          class="mb-3 rounded border px-3 py-2 text-meta {m.mergePreview.blocked
            ? 'border-danger/40 bg-danger/10 text-danger-text'
            : 'border-warn/40 bg-warn/10 text-warn-text'}"
        >
          Will relabel <strong>{m.mergePreview.would_relabel}</strong> objects from
          <strong>{m.mergeSource.display_name}</strong> to
          <strong>{m.mergeTarget.display_name}</strong>
          {#if m.mergePreview.validations_carried_over > 0}
            <!-- 51b05d7: a merge keeps human validations. -->
            &middot; <strong>{m.mergePreview.validations_carried_over}</strong> human
            validation{m.mergePreview.validations_carried_over === 1 ? '' : 's'} will carry
            over
          {/if}
          {#if m.mergePreview.holdout_blocking > 0}
            &middot; <strong>{m.mergePreview.holdout_blocking}</strong> test-holdout objects
            block this merge
          {/if}
          {#if m.mergePreview.blocked}
            <div class="mt-1 font-semibold">
              Blocked — a real merge will 409 until the holdout conflict is resolved.
            </div>
          {/if}
        </div>
      {/if}
    {/if}

    <div class="flex justify-end gap-2">
      <button type="button" class="btn" onclick={m.closeMerge} disabled={busy}>
        Cancel
      </button>
      <button
        type="button"
        class="btn btn-primary"
        onclick={() => void m.submitMerge()}
        disabled={busy ||
          m.mergeSourceId == null ||
          m.mergeTargetId == null ||
          m.mergePreviewBusy ||
          m.mergePreview == null ||
          m.mergePreview?.blocked}
      >
        {busy ? 'Merging…' : 'Merge'}
      </button>
    </div>
  </Modal>
{/if}
