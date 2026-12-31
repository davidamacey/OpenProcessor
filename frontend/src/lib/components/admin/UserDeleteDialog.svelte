<script lang="ts">
  /**
   * Delete a person, in two steps that both show served facts. First the question, with how many
   * libraries and photos go with them. Once the server has scheduled it, the day it will be
   * carried out and a way to cancel; a person already being deleted opens straight on that
   * second step. Nothing here knows how long the wait is: the day comes from the server.
   */
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import type { AdminUserView } from '$lib/api_admin';
  import { formatDay } from '$lib/format/date';
  import { plural } from '$lib/format/plural';

  interface Props {
    /** The person as served: `deleting` with `delete_after` once the delete has been accepted. */
    user: AdminUserView;
    busy: boolean;
    ondelete: () => void;
    oncancelDeletion: () => void;
    onclose: () => void;
  }
  let { user, busy, ondelete, oncancelDeletion, onclose }: Props = $props();
</script>

{#if user.state === 'deleting'}
  <Modal label="Deletion of {user.display_name}" {onclose}>
    <h2 class="mb-1 text-title font-semibold text-fg-1">
      {user.display_name} is being deleted
    </h2>
    <p class="mb-4 text-body text-fg-1" data-testid="delete-date">
      Their {plural(user.library_count, 'library', 'libraries')} and
      {plural(user.photo_count, 'photo')}
      {#if user.delete_cancellable}
        are deleted on <strong>{formatDay(user.delete_after)}</strong>. Until then you can
        cancel and nothing is lost.
      {:else}
        were due to be deleted on <strong>{formatDay(user.delete_after)}</strong>. The
        deletion goes on and can no longer be canceled.
      {/if}
    </p>
    <div class="flex justify-end gap-2">
      <Button onclick={onclose} data-testid="delete-done">Close</Button>
      {#if user.delete_cancellable}
        <Button
          variant="primary"
          loading={busy}
          onclick={oncancelDeletion}
          data-testid="delete-cancel"
        >
          Cancel deletion
        </Button>
      {/if}
    </div>
  </Modal>
{:else}
  <ConfirmDialog
    title="Delete {user.display_name}"
    confirmLabel="Delete user"
    danger
    {busy}
    onconfirm={ondelete}
    oncancel={onclose}
  >
    <p data-testid="delete-counts">
      {user.display_name} is signed out now and cannot sign in again. Their
      {plural(user.library_count, 'library', 'libraries')} and
      {plural(user.photo_count, 'photo')} are deleted on a day the server sets, and you can
      cancel until then.
    </p>
  </ConfirmDialog>
{/if}
