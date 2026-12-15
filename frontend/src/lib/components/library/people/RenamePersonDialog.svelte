<script lang="ts">
  import { untrack } from 'svelte';
  /**
   * "Name this person" / "Rename": one text field. The name is a label the person chooses; the
   * server holds the rules for it and its reason is shown when it refuses.
   */
  import Modal from '$components/Modal.svelte';

  interface Props {
    /** The name now, or null while the person is unnamed. */
    name: string | null;
    /** Saves the name; false when the server refused it (its reason is already shown). */
    onsave: (name: string) => Promise<boolean>;
    onclose: () => void;
  }
  let { name, onsave, onclose }: Props = $props();

  // the field starts at the name and is the person's edit

  let value = $state(untrack(() => name ?? ''));
  let busy = $state(false);
  const trimmed = $derived(value.trim());

  async function submit(e: SubmitEvent): Promise<void> {
    e.preventDefault();
    if (!trimmed || busy) return;
    busy = true;
    const ok = await onsave(trimmed);
    busy = false;
    if (ok) onclose();
  }

  function focus(node: HTMLInputElement): void {
    node.focus();
    node.select();
  }
</script>

<Modal
  label={name ? 'Rename this person' : 'Name this person'}
  onclose={busy ? undefined : onclose}
>
  <h3 class="mb-3 text-title font-semibold text-fg-1">
    {name ? 'Rename this person' : 'Name this person'}
  </h3>
  <form onsubmit={submit}>
    <label class="mb-4 block text-body">
      <span class="mb-1 block text-meta text-fg-2">Name</span>
      <input
        type="text"
        class="input w-full"
        bind:value
        maxlength="200"
        autocomplete="off"
        data-testid="person-name-input"
        use:focus
      />
      <span class="mt-1 block text-caption text-fg-3">
        Shown on this person's page and used to find their photos.
      </span>
    </label>
    <div class="flex justify-end gap-2">
      <button type="button" class="btn" disabled={busy} onclick={onclose}>Cancel</button>
      <button
        type="submit"
        class="btn btn-primary"
        disabled={!trimmed || busy}
        aria-busy={busy}
        data-testid="person-name-save"
      >
        {busy ? 'Saving…' : 'Save name'}
      </button>
    </div>
  </form>
</Modal>
