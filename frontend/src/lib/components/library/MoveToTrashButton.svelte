<script lang="ts">
  /**
   * "Move to trash" for one video or one GPS track, with its confirm step. The item waits in the
   * one trash, where it can be restored; the toast offers the undo and the page goes back to the
   * tracks view (the item's own page answers 404 while it is in the trash).
   */
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import Button from '$components/ui/Button.svelte';
  import { apiErrorText } from '$lib/api_errors';
  import { undoLibraryOperation } from '$lib/api_library';
  import { moveTracks, moveVideos } from '$lib/api_libraryVideo';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { toastStore } from '$stores/toast.svelte';

  interface Props {
    kind: 'video' | 'track';
    id: string;
  }
  let { kind, id }: Props = $props();

  const NOUN = $derived(kind === 'video' ? 'video' : 'GPS track');
  let asking = $state(false);
  let busy = $state(false);

  async function undo(opId: string): Promise<void> {
    try {
      await undoLibraryOperation(opId);
      toastStore.success('Undone');
    } catch (e) {
      toastStore.error(apiErrorText(e));
    }
  }

  async function trash(): Promise<void> {
    if (busy) return;
    busy = true;
    try {
      const res = await (kind === 'video' ? moveVideos : moveTracks)([id], true);
      asking = false;
      toastStore.push({
        kind: 'success',
        text: `The ${NOUN} is in the trash`,
        ttl_ms: 8000,
        ...(res.op_id
          ? { action: { label: 'Undo', run: () => void undo(res.op_id!) } }
          : {}),
      });
      await goto(resolve(libraryHref('/library/places?view=tracks') as '/'));
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      busy = false;
    }
  }
</script>

<Button icon="trash" data-testid="move-to-trash" onclick={() => (asking = true)}>
  Move to trash
</Button>

{#if asking}
  <ConfirmDialog
    title="Move this {NOUN} to the trash?"
    confirmLabel="Move to trash"
    danger
    {busy}
    onconfirm={() => void trash()}
    oncancel={() => (asking = false)}
  >
    <p class="text-body text-fg-1" data-testid="move-to-trash-text">
      The {NOUN} leaves the library and waits in the trash, where you can restore it, before
      it is erased. The file in your source folder is never touched.
    </p>
  </ConfirmDialog>
{/if}
