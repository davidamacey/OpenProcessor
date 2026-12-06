<script lang="ts">
  /**
   * "Connect a phone" where a new owner lands (the empty library): one button that opens the same
   * connect dialog as the Phones page. The dialog's sentences are the served words of the Phones
   * list, read when the button is pressed.
   */
  import Button from '$components/ui/Button.svelte';
  import type { PhoneScreenWords } from '$contracts/ts/libraryWire';
  import { getPhoneDevices } from '$lib/api_libraryPhones';
  import ConnectPhoneDialog from '$lib/components/library/phones/ConnectPhoneDialog.svelte';
  import { toastStore } from '$stores/toast.svelte';

  let words = $state<PhoneScreenWords | null>(null);
  let busy = $state(false);

  async function open(): Promise<void> {
    if (busy) return;
    busy = true;
    try {
      words = (await getPhoneDevices(null)).words;
    } catch {
      toastStore.error('The phone connection did not load');
    } finally {
      busy = false;
    }
  }
</script>

<div
  class="mx-auto mt-4 flex max-w-md flex-col items-center gap-2 text-center"
  data-testid="connect-phone-entry"
>
  <p class="text-body text-fg-2">Photos on your phone? Back them up into this library.</p>
  <Button icon="qr-code" loading={busy} data-testid="connect-phone-open" onclick={open}>
    Connect a phone
  </Button>
</div>
{#if words}
  <ConnectPhoneDialog {words} onclose={() => (words = null)} />
{/if}
