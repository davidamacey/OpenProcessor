<script lang="ts">
  /**
   * "Save this search": a name, then the words and filters of the search on screen are kept as
   * a saved search (`POST {L}/search/save`). The server's own sentence is shown when it
   * refuses. The dialog says what is being kept with the same chips the screen shows.
   */
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import { focusOnMount } from '$lib/actions/focusOnMount';
  import { apiErrorText } from '$lib/api_errors';

  interface Props {
    /** What is kept, in words: the search's words and filter chips. */
    summary: string;
    onsave: (title: string) => Promise<void>;
    onclose: () => void;
  }
  let { summary, onsave, onclose }: Props = $props();

  let title = $state('');
  let busy = $state(false);
  let error = $state<string | null>(null);

  async function save(e: SubmitEvent): Promise<void> {
    e.preventDefault();
    if (busy || title.trim() === '') return;
    busy = true;
    error = null;
    try {
      await onsave(title.trim());
    } catch (err) {
      error = apiErrorText(err);
    } finally {
      busy = false;
    }
  }
</script>

<Modal label="Save this search" {onclose} data-testid="save-search-dialog">
  <h2 class="mb-1 text-title font-semibold text-fg-1">Save this search</h2>
  <p class="mb-3 text-meta text-fg-2" data-testid="save-search-summary">{summary}</p>
  <form onsubmit={save} class="flex flex-col gap-3">
    <label class="block text-body">
      <span class="mb-1 block text-meta text-fg-2">Name</span>
      <input
        class="input w-full"
        type="text"
        bind:value={title}
        maxlength="200"
        required
        use:focusOnMount
        data-testid="save-search-title"
      />
    </label>
    {#if error}
      <p class="text-body text-danger-text" role="alert" data-testid="save-search-error">
        {error}
      </p>
    {/if}
    <div class="flex flex-wrap gap-2">
      <Button
        type="submit"
        variant="primary"
        loading={busy}
        disabled={title.trim() === ''}
        data-testid="save-search-confirm"
      >
        Save search
      </Button>
      <Button onclick={onclose}>Cancel</Button>
    </div>
  </form>
</Modal>
