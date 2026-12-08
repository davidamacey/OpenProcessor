<script lang="ts">
  /**
   * Set or change the locked-folder PIN: six digits, typed twice. The field asks a phone for the
   * numeric keyboard. The PIN is held in this dialog only and handed to the caller once.
   */
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import PasswordInput from '$components/ui/PasswordInput.svelte';

  interface Props {
    changing: boolean;
    busy: boolean;
    onsubmit: (pin: string) => void;
    oncancel: () => void;
  }
  let { changing, busy, onsubmit, oncancel }: Props = $props();

  let pin = $state('');
  let again = $state('');
  const id = $props.id();
  const valid = $derived(/^\d{6}$/.test(pin));
</script>

<Modal label={changing ? 'Change PIN' : 'Set a PIN'} onclose={oncancel}>
  <form
    class="space-y-3"
    onsubmit={(e) => {
      e.preventDefault();
      onsubmit(pin);
    }}
    data-testid="pin-form"
  >
    <h2 class="text-title font-semibold text-fg-1">
      {changing ? 'Change PIN' : 'Set a PIN'}
    </h2>
    <div>
      <label class="mb-1 block text-control text-fg-1" for="pin-{id}">New PIN</label>
      <PasswordInput
        id="pin-{id}"
        class="tracking-widest"
        inputmode="numeric"
        pattern="[0-9]*"
        maxlength={6}
        autocomplete="off"
        showLabel="Show PIN"
        aria-describedby="pin-help-{id}"
        bind:value={pin}
        data-testid="pin-input"
        toggleTestid="pin-input-toggle"
      />
      <p id="pin-help-{id}" class="mt-1 text-meta text-fg-2">Six digits.</p>
    </div>
    <div>
      <label class="mb-1 block text-control text-fg-1" for="pin-again-{id}">
        Type it again
      </label>
      <PasswordInput
        id="pin-again-{id}"
        class="tracking-widest"
        inputmode="numeric"
        pattern="[0-9]*"
        maxlength={6}
        autocomplete="off"
        showLabel="Show re-entered PIN"
        bind:value={again}
        data-testid="pin-again"
        toggleTestid="pin-again-toggle"
      />
    </div>
    <div class="flex justify-end gap-2">
      <Button onclick={oncancel}>Cancel</Button>
      <Button
        type="submit"
        variant="primary"
        loading={busy}
        disabled={!valid || pin !== again}
        disabledReason={valid ? 'The two PINs are different' : 'The PIN is six digits'}
        data-testid="pin-save"
      >
        {changing ? 'Change PIN' : 'Set PIN'}
      </Button>
    </div>
  </form>
</Modal>
