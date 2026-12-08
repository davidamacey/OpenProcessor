<script lang="ts">
  /**
   * The library as it was just before the last restore, kept on the server until the person
   * decides: "Undo the restore" puts it back, "Delete the old library" removes it. Each act asks once
   * with the served sentence and the size. The product never drops it on its own.
   */
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import type { KeptDatabase } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { formatBytes } from '$lib/format/bytes';
  import { formatInstant } from '$lib/format/date';
  import { maintenance } from '$stores/maintenance.svelte';

  interface Props {
    kept: KeptDatabase;
    onundo: () => Promise<void>;
    ondiscard: () => Promise<void>;
  }
  let { kept, onundo, ondiscard }: Props = $props();

  const DELETE_LABEL = 'Delete the old library';
  let asking = $state<'undo' | 'discard' | null>(null);
  let busy = $state(false);
  let error = $state<string | null>(null);

  const closed = $derived(maintenance.state.level !== 'off');

  function ask(which: 'undo' | 'discard'): void {
    error = null;
    asking = which;
  }

  async function confirm(): Promise<void> {
    if (busy || !asking) return;
    busy = true;
    error = null;
    try {
      await (asking === 'undo' ? onundo() : ondiscard());
      asking = null;
    } catch (e) {
      error = apiErrorText(e);
    } finally {
      busy = false;
    }
  }
</script>

<div
  class="mb-6 flex flex-col gap-3 rounded-card border border-warn-line bg-warn-soft p-4 lg:flex-row lg:items-start"
  data-testid="kept-database"
>
  <div class="flex min-w-0 flex-1 items-start gap-3">
    <Icon name="archived" size={20} class="mt-0.5 shrink-0 text-warn-text" />
    <div class="min-w-0 flex-1">
      <p class="text-body font-semibold text-fg-1">{kept.sentence}</p>
      <p class="text-meta text-fg-2 tabular-nums">
        {formatBytes(kept.size_bytes)} kept since {formatInstant(kept.created_at)}
      </p>
    </div>
  </div>
  <div class="flex flex-col gap-2 lg:shrink-0 lg:flex-row">
    <Button
      icon="undo-2"
      class="w-full touch:min-h-11 lg:w-auto"
      disabled={closed}
      disabledReason={maintenance.state.message}
      data-testid="kept-undo"
      onclick={() => ask('undo')}
    >
      Undo the restore
    </Button>
    <Button
      icon="trash"
      class="w-full border-danger-line text-danger-text touch:min-h-11 lg:w-auto"
      disabled={closed}
      disabledReason={maintenance.state.message}
      data-testid="kept-discard"
      onclick={() => ask('discard')}
    >
      Delete the old library
    </Button>
  </div>
</div>

{#if asking}
  {@const undoing = asking === 'undo'}
  <Modal
    label={undoing ? 'Undo the restore' : DELETE_LABEL}
    onclose={busy ? undefined : () => (asking = null)}
    data-testid="kept-dialog"
  >
    <h2 class="mb-2 text-title font-semibold text-fg-1">
      {undoing ? 'Undo the restore' : DELETE_LABEL}
    </h2>
    <p class="mb-2 text-body text-fg-1">
      {undoing ? kept.undo_message : kept.discard_message}
    </p>
    <p class="mb-3 text-body text-fg-2 tabular-nums">
      Size: {formatBytes(kept.size_bytes)}
    </p>
    {#if undoing && kept.lost_by_undo}
      <p class="mb-3 text-body text-fg-1" data-testid="kept-lost">
        <span class="text-meta text-fg-2">Lost by undoing</span>
        <span class="block font-semibold">{kept.lost_by_undo}</span>
      </p>
    {/if}
    {#if error}
      <p class="mb-3 text-body text-danger-text" role="alert">{error}</p>
    {/if}
    <div class="flex justify-end gap-2">
      <Button
        class="touch:min-h-11"
        disabled={busy}
        data-testid="kept-cancel"
        onclick={() => (asking = null)}
      >
        Cancel
      </Button>
      <Button
        variant={undoing ? 'primary' : 'danger'}
        class="touch:min-h-11"
        loading={busy}
        data-testid="kept-confirm"
        onclick={() => void confirm()}
      >
        {undoing ? 'Undo the restore' : DELETE_LABEL}
      </Button>
    </div>
  </Modal>
{/if}
