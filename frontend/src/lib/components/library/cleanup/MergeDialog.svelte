<script lang="ts">
  /**
   * "Keep the best" for every stack of near copies: first a served dry run says how many photos
   * the merge touches, then one press runs it as one operation the person can undo. A refusal
   * is shown in the server's words and the dialog stays open.
   */
  import { untrack } from 'svelte';
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { apiErrorText } from '$lib/api_errors';
  import { undoLibraryOperation } from '$lib/api_library';
  import { postCleanupMerge } from '$lib/api_libraryTidy';
  import { plural } from '$lib/format/plural';
  import { toastStore } from '$stores/toast.svelte';

  interface Props {
    onclose: () => void;
    /** The merge ran: the page reads its categories again. */
    ondone: () => void;
  }
  let { onclose, ondone }: Props = $props();

  const UNDO_TTL_MS = 8000;
  const request = { stack_ids: null, all_near_copies: true } as const;
  let counted = $state<'loading' | 'ready' | 'failed'>('loading');
  let photos = $state(0);
  let busy = $state(false);
  let error = $state<string | null>(null);

  $effect(() => {
    untrack(() => {
      postCleanupMerge({ ...request, dry_run: true }).then(
        (res) => {
          photos = res.n_photos;
          counted = 'ready';
        },
        (e) => {
          error = apiErrorText(e);
          counted = 'failed';
        },
      );
    });
  });

  async function merge(): Promise<void> {
    if (busy) return;
    busy = true;
    error = null;
    try {
      const res = await postCleanupMerge({ ...request, dry_run: false });
      const said = `${plural(res.n_photos, 'photo')} merged`;
      toastStore.push({
        kind: 'success',
        text: said,
        ttl_ms: UNDO_TTL_MS,
        ...(res.op_id
          ? { action: { label: 'Undo', run: () => void undo(res.op_id as string) } }
          : {}),
      });
      ondone();
      onclose();
    } catch (e) {
      error = apiErrorText(e);
    } finally {
      busy = false;
    }
  }

  async function undo(opId: string): Promise<void> {
    try {
      await undoLibraryOperation(opId);
      toastStore.success('Merge undone');
      ondone();
    } catch (e) {
      toastStore.error(apiErrorText(e));
    }
  }
</script>

<Modal
  label="Keep the best, merge the rest"
  onclose={busy ? undefined : onclose}
  panelClass="max-h-[90vh] w-full max-w-lg overflow-y-auto rounded-modal border border-line bg-surface-3 p-5 shadow-e3"
  data-testid="merge-dialog"
>
  <h2 class="text-title font-semibold text-fg-1">Keep the best, merge the rest</h2>
  <p class="mt-1 mb-4 text-meta text-fg-2">
    In each stack of near copies the best photo stays and takes on the albums, keywords
    and favourite of the others. The others go to the trash. You can undo it.
  </p>
  <div class="rounded-card border border-line bg-surface-1 p-3" aria-live="polite">
    {#if counted === 'loading'}
      <div data-testid="merge-loading"><Skeleton lines={2} /></div>
    {:else if counted === 'ready'}
      <p class="text-body tabular-nums text-fg-1" data-testid="merge-count">
        {plural(photos, 'photo')} in these stacks would change.
      </p>
    {/if}
  </div>
  {#if error}
    <p class="mt-3 text-body text-danger-text" role="alert" data-testid="merge-error">
      {error}
    </p>
  {/if}
  <div class="mt-4 flex flex-wrap justify-end gap-2">
    <Button
      class="touch:min-h-11"
      disabled={busy}
      data-testid="merge-cancel"
      onclick={onclose}
    >
      Cancel
    </Button>
    <Button
      variant="primary"
      icon="merge"
      class="touch:min-h-11"
      loading={busy}
      disabled={counted !== 'ready' || photos === 0}
      disabledReason={counted === 'ready' && photos === 0
        ? 'There is nothing to merge'
        : undefined}
      data-testid="merge-confirm"
      onclick={() => void merge()}
    >
      Keep the best
    </Button>
  </div>
</Modal>
