<script lang="ts">
  /** "Forget this phone": one question, the phone's name, and the server's refusal if it fails. */
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import type { PhoneDevice, PhoneScreenWords } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { forgetPhoneDevice } from '$lib/api_libraryPhones';

  interface Props {
    device: PhoneDevice;
    /** The served sentences of the page (`PhoneDevices.words`). */
    words: PhoneScreenWords;
    onforgot: (device: PhoneDevice) => void;
    onclose: () => void;
  }
  let { device, words, onforgot, onclose }: Props = $props();

  let busy = $state(false);
  let failure = $state('');

  async function forget(): Promise<void> {
    if (busy) return;
    busy = true;
    failure = '';
    try {
      await forgetPhoneDevice(device.device_id);
      onforgot(device);
    } catch (e) {
      failure = apiErrorText(e);
    } finally {
      busy = false;
    }
  }
</script>

<ConfirmDialog
  title="Forget {device.name}"
  confirmLabel="Forget phone"
  danger
  {busy}
  focusConfirm={false}
  onconfirm={() => void forget()}
  oncancel={onclose}
>
  <p>{words.forget_body}</p>
  {#if failure}
    <p class="text-danger-text" role="alert" data-testid="forget-failure">{failure}</p>
  {/if}
</ConfirmDialog>
