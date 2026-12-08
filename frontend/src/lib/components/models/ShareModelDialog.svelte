<script lang="ts">
  /**
   * Confirm a sharing change for one of the active project's promoted
   * models (`PUT {scoped}/models/{name}/sharing`, projects P2 §5.5).
   * `model` is the page's CURRENT served entry, so after a
   * `revision_conflict` reload the next confirm carries the fresh served
   * revision. A refusal shows the served message verbatim; a 409 `in_use`
   * lists the served projects and a 503 `config_store_unavailable` (the
   * server could not read every project) says so; both offer the served
   * `force` behind a two-step confirm, the 503 also a plain retry.
   */
  import {
    forceUnshareText,
    forceUnshareUnreadableText,
    shareConfirmText,
    unshareConfirmText,
    usedByText,
  } from '$lib/modelSharing';
  import type { ModelSharing } from '$lib/models/modelSharingController.svelte';
  import type { ModelInfo, ModelSharingUser } from '$lib/types_models';
  import { toastStore } from '$stores/toast.svelte';
  import Modal from '$components/Modal.svelte';

  interface Props {
    model: ModelInfo | null;
    sharing: ModelSharing;
    onclose: () => void;
  }
  let { model, sharing, onclose }: Props = $props();

  let errorText = $state<string | null>(null);
  let conflict = $state(false);
  let inUse = $state<ModelSharingUser[] | null>(null);
  let unreadable = $state(false);
  let forceArmed = $state(false);
  let openFor = $state<string | null>(null);

  $effect(() => {
    const name = model?.name ?? null;
    if (name !== openFor) {
      openFor = name;
      errorText = null;
      conflict = false;
      inUse = null;
      unreadable = false;
      forceArmed = false;
    }
  });

  const busy = $derived(model != null && sharing.pending === model.name);

  async function confirm(force = false): Promise<void> {
    if (!model) return;
    const res = await sharing.toggle(model, force);
    if (res.ok) {
      const users = res.response.used_by ?? [];
      toastStore.success(
        (res.response.shared
          ? `${res.response.name} is shared with other projects.`
          : `${res.response.name} is no longer shared.`) +
          (users.length ? ` Used by: ${usedByText(users)}.` : ''),
      );
      onclose();
      return;
    }
    forceArmed = false;
    errorText = res.message;
    conflict = res.code === 'revision_conflict';
    inUse = res.code === 'in_use' ? res.usedBy : null;
    unreadable = res.code === 'config_store_unavailable' && model.shared;
  }
</script>

{#if model}
  <Modal label="Model sharing" {onclose} data-testid="share-model-dialog">
    <h3 class="mb-1 text-title font-semibold">
      {model.shared ? 'Stop sharing' : 'Share with other projects'}
    </h3>
    <p class="mb-3 break-all text-meta text-fg-3"><code>{model.name}</code></p>
    <p class="mb-3 text-body text-fg-2" data-testid="share-model-text">
      {model.shared ? unshareConfirmText(model.name) : shareConfirmText(model.name)}
    </p>

    {#if errorText}
      <div class="mb-3 text-meta text-danger-text" data-testid="share-model-error">
        <p>{errorText}</p>
        {#if conflict}
          <p class="mt-1 text-fg-2" data-testid="share-model-reloaded">
            Reloaded the latest sharing state. Confirm again to apply it.
          </p>
        {/if}
        {#if inUse || unreadable}
          {#if inUse?.length}
            <p class="mt-1 text-fg-2" data-testid="share-model-in-use">
              Used by: {usedByText(inUse)}
            </p>
          {/if}
          {#if forceArmed}
            <p class="mt-2 text-warn-text" data-testid="share-model-force-warning">
              {inUse
                ? forceUnshareText(inUse.map((u) => u.project))
                : forceUnshareUnreadableText()}
            </p>
            <button
              type="button"
              class="btn btn-sm mt-2 text-danger-text"
              data-testid="share-model-force-confirm"
              disabled={busy}
              onclick={() => void confirm(true)}
            >
              Confirm: unshare anyway
            </button>
          {:else}
            <button
              type="button"
              class="btn btn-sm mt-2 text-danger-text"
              data-testid="share-model-force"
              disabled={busy}
              onclick={() => (forceArmed = true)}
            >
              Unshare anyway
            </button>
          {/if}
          {#if unreadable}
            <button
              type="button"
              class="btn btn-sm ml-2 mt-2"
              data-testid="share-model-retry"
              disabled={busy}
              onclick={() => void confirm()}
            >
              Retry
            </button>
          {/if}
        {/if}
      </div>
    {/if}

    <div class="flex items-center justify-end gap-2">
      <button type="button" class="btn" onclick={onclose} disabled={busy}>Cancel</button>
      <button
        type="button"
        class="btn btn-primary"
        data-testid="share-model-confirm"
        disabled={busy}
        onclick={() => void confirm()}
      >
        {busy ? 'Saving…' : model.shared ? 'Stop sharing' : 'Share'}
      </button>
    </div>
  </Modal>
{/if}
