<script lang="ts">
  /** Deletes one print or book document, asking once: its exported files go with it. */
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import type { PrintCard } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { deletePrint } from '$lib/api_libraryPrints';
  import { toastStore } from '$stores/toast.svelte';

  interface Props {
    print: Pick<PrintCard, 'print_id' | 'title'>;
    onclose: () => void;
    ondeleted: (printId: string) => void;
  }
  let { print, onclose, ondeleted }: Props = $props();

  let busy = $state(false);
  let error = $state<string | null>(null);

  async function remove(): Promise<void> {
    busy = true;
    error = null;
    try {
      await deletePrint(print.print_id);
      toastStore.success(`Deleted ${print.title}`);
      ondeleted(print.print_id);
    } catch (e) {
      error = apiErrorText(e);
    } finally {
      busy = false;
    }
  }
</script>

<Modal
  label={`Delete ${print.title}`}
  onclose={busy ? undefined : onclose}
  data-testid="print-delete-dialog"
>
  <h2 class="mb-2 text-title font-semibold break-words text-fg-1">
    Delete {print.title}
  </h2>
  <p class="mb-3 text-body text-fg-2">
    The layout and its exported files are deleted. Your photos stay. This cannot be
    undone.
  </p>
  {#if error}
    <p
      class="mb-3 text-body text-danger-text"
      role="alert"
      data-testid="print-delete-error"
    >
      {error}
    </p>
  {/if}
  <div class="flex justify-end gap-2">
    <Button onclick={onclose} disabled={busy}>Cancel</Button>
    <Button
      variant="danger"
      loading={busy}
      data-testid="print-delete-confirm"
      onclick={() => void remove()}
    >
      Delete
    </Button>
  </div>
</Modal>
