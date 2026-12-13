<script lang="ts">
  /**
   * "Connect a phone" where a new owner lands (the empty library): one button that opens the same
   * connect dialog as the Phones page. The dialog's sentences are the served words of the Phones
   * list, read when the entry appears, so a library the server will not pair a phone with (the
   * built-in one answers `409 project_reserved`) shows that refusal and no button.
   */
  import { onMount } from 'svelte';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import type { PhoneScreenWords } from '$contracts/ts/libraryWire';
  import { ApiError } from '$lib/api_errors';
  import { getPhoneDevices } from '$lib/api_libraryPhones';
  import ConnectPhoneDialog from '$lib/components/library/phones/ConnectPhoneDialog.svelte';

  let words = $state<PhoneScreenWords | null>(null);
  let failure = $state<unknown>(null);
  let connecting = $state(false);
  const ctrl = new AbortController();

  // A refusal (a 4xx) names what the server will not do; asking again changes nothing.
  const refused = $derived(
    failure instanceof ApiError && failure.status >= 400 && failure.status < 500,
  );

  async function read(): Promise<void> {
    failure = null;
    try {
      words = (await getPhoneDevices(null, ctrl.signal)).words;
    } catch (e) {
      if (!ctrl.signal.aborted) failure = e;
    }
  }
  onMount(() => {
    void read();
    return () => ctrl.abort();
  });
</script>

<div
  class="mx-auto mt-4 flex max-w-md flex-col items-center gap-2 text-center"
  data-testid="connect-phone-entry"
>
  {#if failure}
    <ErrorState
      title={refused
        ? 'A phone cannot back up into this library'
        : 'The phone connection did not load'}
      error={failure}
      onretry={refused ? undefined : () => void read()}
    />
  {:else if words}
    <p class="text-body text-fg-2">
      Photos on your phone? Back them up into this library.
    </p>
    <Button
      icon="qr-code"
      data-testid="connect-phone-open"
      onclick={() => (connecting = true)}
    >
      Connect a phone
    </Button>
  {/if}
</div>
{#if connecting && words}
  <ConnectPhoneDialog {words} onclose={() => (connecting = false)} />
{/if}
