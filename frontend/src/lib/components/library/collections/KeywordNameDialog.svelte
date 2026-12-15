<script lang="ts">
  import { untrack } from 'svelte';
  /**
   * Asks for a keyword's name: a new top-level keyword, a child of one, or a rename. The
   * server's refusal (a name already taken, say) is shown as sent.
   */
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import { apiErrorText } from '$lib/api_errors';

  interface Props {
    title: string;
    confirmLabel: string;
    initial?: string;
    /** Saves the name; rejects with the server's error. */
    onsave: (name: string) => Promise<void>;
    onclose: () => void;
  }
  let { title, confirmLabel, initial = '', onsave, onclose }: Props = $props();

  let name = $state(untrack(() => initial));
  let busy = $state(false);
  let error = $state<string | null>(null);

  async function submit(e: SubmitEvent): Promise<void> {
    e.preventDefault();
    if (busy || name.trim() === '') return;
    busy = true;
    error = null;
    try {
      await onsave(name.trim());
    } catch (err) {
      error = apiErrorText(err);
    } finally {
      busy = false;
    }
  }
</script>

<Modal label={title} {onclose} data-testid="keyword-dialog">
  <h2 class="mb-3 text-title font-semibold text-fg-1">{title}</h2>
  <form onsubmit={submit} class="flex flex-col gap-3">
    <label class="block text-body">
      <span class="mb-1 block text-meta text-fg-2">Keyword</span>
      <input
        class="input w-full"
        type="text"
        bind:value={name}
        maxlength="200"
        required
        data-testid="keyword-name"
      />
      <span class="mt-1 block text-caption text-fg-3">
        A short word or phrase, such as Lisbon or Birthday.
      </span>
    </label>
    {#if error}
      <p class="text-body text-danger-text" role="alert" data-testid="keyword-error">
        {error}
      </p>
    {/if}
    <div class="flex justify-end gap-2">
      <Button onclick={onclose}>Cancel</Button>
      <Button
        type="submit"
        variant="primary"
        loading={busy}
        disabled={name.trim() === ''}
        title={name.trim() === '' ? 'Type a keyword first' : undefined}
        data-testid="keyword-save"
      >
        {confirmLabel}
      </Button>
    </div>
  </form>
</Modal>
