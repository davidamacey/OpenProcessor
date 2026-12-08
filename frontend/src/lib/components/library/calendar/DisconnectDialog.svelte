<script lang="ts">
  /**
   * Disconnects a calendar account, asking once. Keeping what was read leaves the stored events
   * and matches as a snapshot and removes only the connection; deleting them too is the other
   * choice. The message after it gives the counts the server answered.
   */
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import type { CalendarAccount } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { disconnectAccount } from '$lib/api_libraryCalendar';
  import { plural } from '$lib/format/plural';
  import { toastStore } from '$stores/toast.svelte';

  interface Props {
    account: CalendarAccount;
    onclose: () => void;
    ondone: () => void;
  }
  let { account, onclose, ondone }: Props = $props();

  let purge = $state(false);
  let busy = $state(false);
  let error = $state<string | null>(null);

  async function disconnect(): Promise<void> {
    busy = true;
    error = null;
    try {
      const done = await disconnectAccount(account.account_id, purge);
      toastStore.success(
        purge
          ? `Disconnected ${account.display_name}. ${plural(done.n_events_deleted, 'event')} and ${plural(done.n_matches_deleted, 'match', 'matches')} deleted`
          : `Disconnected ${account.display_name}. Its stored events were kept`,
      );
      if (account.provider === 'google' && !done.revoked) {
        toastStore.warn(
          'Google did not confirm that the access was removed. You can remove it in your Google account settings.',
        );
      }
      ondone();
    } catch (e) {
      error = apiErrorText(e);
    } finally {
      busy = false;
    }
  }
</script>

<Modal
  label={`Disconnect ${account.display_name}`}
  onclose={busy ? undefined : onclose}
  data-testid="disconnect-dialog"
>
  <h2 class="mb-2 text-title font-semibold text-fg-1">
    Disconnect <span class="break-all">{account.display_name}</span>
  </h2>
  <p class="mb-3 text-body text-fg-2">
    OpenProcessor stops reading this calendar. This cannot be undone: connecting it again
    reads it from the start.
  </p>
  <fieldset class="mb-3 flex flex-col gap-2" disabled={busy}>
    <legend class="mb-1 text-meta text-fg-2">
      What happens to what was already read
    </legend>
    <label class="flex items-start gap-2 text-body text-fg-1 touch:min-h-11">
      <input
        type="radio"
        name="purge"
        class="mt-1"
        checked={!purge}
        onchange={() => (purge = false)}
      />
      <span>
        Keep what was already stored
        <span class="block text-meta text-fg-3">
          The events stay as a snapshot. Only the connection is removed.
        </span>
      </span>
    </label>
    <label class="flex items-start gap-2 text-body text-fg-1 touch:min-h-11">
      <input
        type="radio"
        name="purge"
        class="mt-1"
        checked={purge}
        onchange={() => (purge = true)}
      />
      <span>
        Delete the {plural(account.n_events, 'stored event')} and {plural(
          account.n_matches,
          'match',
          'matches',
        )} too
        <span class="block text-meta text-fg-3">Accepted matches go with them.</span>
      </span>
    </label>
  </fieldset>
  {#if error}
    <p
      class="mb-3 text-body text-danger-text"
      role="alert"
      data-testid="disconnect-error"
    >
      {error}
    </p>
  {/if}
  <div class="flex justify-end gap-2">
    <Button onclick={onclose} disabled={busy}>Cancel</Button>
    <Button
      variant="danger"
      loading={busy}
      data-testid="disconnect-confirm"
      onclick={() => void disconnect()}
    >
      Disconnect
    </Button>
  </div>
</Modal>
