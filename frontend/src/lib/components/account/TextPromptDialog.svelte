<script lang="ts">
  /** A small dialog that asks for one line of text (a name) and hands it back. */
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import { untrack } from 'svelte';

  interface Props {
    title: string;
    label: string;
    initial: string;
    confirmLabel: string;
    busy?: boolean;
    onsubmit: (value: string) => void;
    oncancel: () => void;
  }
  let {
    title,
    label,
    initial,
    confirmLabel,
    busy = false,
    onsubmit,
    oncancel,
  }: Props = $props();
  let value = $state(untrack(() => initial));
  const id = $props.id();
</script>

<Modal label={title} onclose={oncancel}>
  <form
    class="space-y-3"
    onsubmit={(e) => {
      e.preventDefault();
      onsubmit(value.trim());
    }}
  >
    <h2 class="text-title font-semibold text-fg-1">{title}</h2>
    <div>
      <label class="mb-1 block text-control text-fg-1" for="prompt-{id}">{label}</label>
      <input
        id="prompt-{id}"
        class="input w-full"
        type="text"
        maxlength="100"
        required
        bind:value
        data-testid="prompt-input"
      />
    </div>
    <div class="flex justify-end gap-2">
      <Button onclick={oncancel}>Cancel</Button>
      <Button
        type="submit"
        variant="primary"
        loading={busy}
        disabled={!value.trim() || value.trim() === initial}
        data-testid="prompt-confirm"
      >
        {confirmLabel}
      </Button>
    </div>
  </form>
</Modal>
