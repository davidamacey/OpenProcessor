<script lang="ts">
  /**
   * Connects a CalDAV calendar (iCloud, Nextcloud, Fastmail) by server address, user name and
   * password, or reconnects one: the same address and user name replace the stored password and
   * keep the account's calendars and events, so a reconnect starts with the two the server holds.
   * A refusal is the server's sentence, and the refused password is not kept in the box.
   */
  import { onMount } from 'svelte';
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import PasswordInput from '$components/ui/PasswordInput.svelte';
  import type { CalendarAccount } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { connectCaldav, getCaldavConnection } from '$lib/api_libraryCalendar';
  import { toastStore } from '$stores/toast.svelte';

  interface Props {
    /** The account being reconnected; none for a new connection. */
    account?: Pick<CalendarAccount, 'account_id' | 'display_name'>;
    onclose: () => void;
    onconnected: () => void;
  }
  let { account, onclose, onconnected }: Props = $props();

  const uid = $props.id();
  let server = $state('');
  let username = $state('');
  let password = $state('');
  let busy = $state(false);
  let error = $state<string | null>(null);
  const ready = $derived(
    server.trim() !== '' && username.trim() !== '' && password !== '',
  );
  const title = $derived(
    account ? `Reconnect ${account.display_name}` : 'Connect a CalDAV calendar',
  );

  onMount(() => {
    if (!account) return;
    const ctrl = new AbortController();
    getCaldavConnection(account.account_id, ctrl.signal).then(
      (stored) => {
        // what the person has typed meanwhile stays
        server ||= stored.server_url;
        username ||= stored.username;
      },
      (err) => {
        if (!ctrl.signal.aborted) error = apiErrorText(err);
      },
    );
    return () => ctrl.abort();
  });

  async function connect(e: SubmitEvent): Promise<void> {
    e.preventDefault();
    if (busy || !ready) return;
    busy = true;
    error = null;
    try {
      const made = await connectCaldav({
        server_url: server.trim(),
        username: username.trim(),
        password,
      });
      toastStore.success(`${made.display_name} connected`);
      onconnected();
    } catch (err) {
      error = apiErrorText(err);
      password = '';
    } finally {
      busy = false;
    }
  }
</script>

<Modal label={title} onclose={busy ? undefined : onclose} data-testid="caldav-dialog">
  <h2 class="mb-2 text-title font-semibold break-words text-fg-1">{title}</h2>
  <p class="mb-3 text-body text-fg-2">
    {#if account}
      Use the same server address and user name as before, with the new password. Its
      calendars and events are kept.
    {:else}
      For iCloud, Nextcloud, Fastmail and other CalDAV servers. iCloud needs an
      app-specific password.
    {/if}
  </p>
  <form class="flex flex-col gap-3" onsubmit={connect}>
    <label class="block text-body">
      <span class="mb-1 block text-meta text-fg-2">Server address</span>
      <input
        class="input w-full touch:min-h-11"
        type="url"
        bind:value={server}
        placeholder="https://"
        autocomplete="off"
        data-testid="caldav-server"
      />
    </label>
    <label class="block text-body">
      <span class="mb-1 block text-meta text-fg-2">User name</span>
      <input
        class="input w-full touch:min-h-11"
        type="text"
        bind:value={username}
        autocomplete="off"
        data-testid="caldav-username"
      />
    </label>
    <div class="block text-body">
      <label class="mb-1 block text-meta text-fg-2" for="{uid}-password">Password</label>
      <PasswordInput
        id="{uid}-password"
        bind:value={password}
        autocomplete="off"
        data-testid="caldav-password"
      />
    </div>
    {#if error}
      <p class="text-body text-danger-text" role="alert" data-testid="caldav-error">
        {error}
      </p>
    {/if}
    <div class="mt-1 flex justify-end gap-2">
      <Button onclick={onclose} disabled={busy}>Cancel</Button>
      <Button
        type="submit"
        variant="primary"
        loading={busy}
        disabled={!ready}
        data-testid="caldav-connect"
      >
        {account ? 'Reconnect' : 'Connect'}
      </Button>
    </div>
  </form>
</Modal>
