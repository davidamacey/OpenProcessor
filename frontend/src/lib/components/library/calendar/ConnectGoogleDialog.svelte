<script lang="ts">
  /**
   * Connects Google Calendar, or reconnects an account that stopped working. The server starts the
   * sign-in and says how this browser comes back: `loopback` (this browser reaches the address
   * Google sends it to, so it leaves for Google and returns by itself, finished on the root page)
   * or `paste` (another computer: Google opens in a new tab, and the address its last page shows is
   * pasted here). Nothing of the sign-in is kept: the state lives in the server and the address.
   */
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import type { CalendarAccount } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import {
    completeGoogle,
    reconnectAccount,
    startGoogle,
  } from '$lib/api_libraryCalendar';
  import { projectsStore } from '$stores/projects.svelte';
  import { toastStore } from '$stores/toast.svelte';

  interface Props {
    /** The account to reconnect; left out to connect a new one. */
    account?: CalendarAccount;
    onclose: () => void;
    onconnected: () => void;
  }
  let { account, onclose, onconnected }: Props = $props();

  let phase = $state<'ready' | 'starting' | 'paste' | 'finishing'>('ready');
  let pasted = $state('');
  let error = $state<string | null>(null);
  const title = $derived(
    account ? 'Reconnect Google Calendar' : 'Connect Google Calendar',
  );
  const busy = $derived(phase === 'starting' || phase === 'finishing');

  async function start(): Promise<void> {
    phase = 'starting';
    error = null;
    try {
      const begun = await (account
        ? reconnectAccount(account.account_id)
        : startGoogle(null));
      if (begun.browser_hint === 'paste') {
        window.open(begun.authorization_url, '_blank', 'noopener');
        phase = 'paste';
      } else {
        window.location.assign(begun.authorization_url);
      }
    } catch (e) {
      error = apiErrorText(e);
      phase = 'ready';
    }
  }

  async function finish(e: SubmitEvent): Promise<void> {
    e.preventDefault();
    const project = projectsStore.current;
    if (!project || pasted.trim() === '') return;
    phase = 'finishing';
    error = null;
    try {
      await completeGoogle(project, pasted.trim());
      toastStore.success('Google Calendar is connected');
      onconnected();
    } catch (err) {
      error = apiErrorText(err);
      phase = 'paste';
    }
  }
</script>

<Modal
  label={title}
  onclose={busy ? undefined : onclose}
  data-testid="connect-google-dialog"
  panelClass="w-full max-w-lg rounded-modal border border-line bg-surface-3 p-5 shadow-e3"
>
  <h2 class="mb-2 text-title font-semibold text-fg-1">{title}</h2>
  <p class="mb-2 text-body text-fg-2">
    Google asks you to allow read-only access to your calendars. Your Google password
    never reaches this computer.
  </p>
  <p class="mb-3 text-meta text-fg-3">
    If you are using this page from another computer than the one OpenProcessor runs on,
    Google's last page will not load there. Copy the address from the address bar and
    paste it here instead.
  </p>
  {#if phase === 'paste' || phase === 'finishing'}
    <form class="flex flex-col gap-3" onsubmit={finish}>
      <label class="block text-body">
        <span class="mb-1 block text-meta text-fg-2"
          >Address from the browser's address bar</span
        >
        <textarea
          class="input w-full"
          rows="3"
          bind:value={pasted}
          autocomplete="off"
          spellcheck="false"
          data-testid="google-paste"></textarea>
        <span class="mt-1 block text-caption text-fg-3"
          >It starts with the address Google sent you to and contains "code=".</span
        >
      </label>
      {#if error}
        <p class="text-body text-danger-text" role="alert" data-testid="google-error">
          {error}
        </p>
      {/if}
      <div class="flex justify-end gap-2">
        <Button onclick={onclose} disabled={busy}>Cancel</Button>
        <Button
          type="submit"
          variant="primary"
          loading={phase === 'finishing'}
          disabled={pasted.trim() === ''}
          data-testid="google-finish">Finish connecting</Button
        >
      </div>
    </form>
  {:else}
    {#if error}
      <p class="mb-3 text-body text-danger-text" role="alert" data-testid="google-error">
        {error}
      </p>
    {/if}
    <div class="flex justify-end gap-2">
      <Button onclick={onclose} disabled={busy}>Cancel</Button>
      <Button
        variant="primary"
        icon="external-link"
        loading={phase === 'starting'}
        data-testid="google-continue"
        onclick={() => void start()}>Continue to Google</Button
      >
    </div>
  {/if}
</Modal>
