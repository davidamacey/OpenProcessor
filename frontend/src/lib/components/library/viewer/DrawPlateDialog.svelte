<script lang="ts">
  /**
   * "Add a plate": the box just drawn gets the text the person reads on the plate. The server
   * finds the vehicle the box lies on and refuses a box outside every vehicle or a text it
   * cannot keep, in its own words; the dialog stays open on a refusal so the text can be fixed.
   */
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import type { Box } from '$lib/components/library/viewer/drawBox';
  import { identityTextWords as words } from '$lib/identityText/wordsStore.svelte';
  import { plateReadings } from '$lib/library/plateReadings.svelte';

  interface Props {
    imageId: string;
    box: Box;
    onclose: () => void;
    /** The plate was saved: the viewer shows its boxes. */
    onsaved: () => void;
  }
  let { imageId, box, onclose, onsaved }: Props = $props();

  const MAX_CHARS = 16;
  let text = $state('');
  const typed = $derived(text.trim());
  const add = $derived(words.control('add_plate'));

  async function save(e: SubmitEvent): Promise<void> {
    e.preventDefault();
    if (typed === '' || plateReadings.busy) return;
    if (await plateReadings.draw(imageId, box, typed)) {
      onsaved();
      onclose();
    }
  }
</script>

<Modal label={add.label} onclose={plateReadings.busy ? undefined : onclose}>
  <h3 class="mb-3 text-title font-semibold text-fg-1">{add.label}</h3>
  <form onsubmit={save}>
    <label class="mb-4 block text-body">
      <span class="mb-1 block text-meta text-fg-2">{words.control('switch').label}</span>
      <input
        type="text"
        class="input w-full font-mono"
        maxlength={MAX_CHARS}
        autocomplete="off"
        autocapitalize="characters"
        spellcheck="false"
        bind:value={text}
        data-testid="draw-plate-text"
      />
      <span class="mt-1 block text-caption text-fg-3">{add.help}</span>
    </label>
    {#if plateReadings.error}
      <p
        class="mb-3 text-body text-danger-text"
        role="alert"
        data-testid="draw-plate-error"
      >
        {plateReadings.error}
      </p>
    {/if}
    <div class="flex justify-end gap-2">
      <Button onclick={onclose} disabled={plateReadings.busy}>Cancel</Button>
      <Button
        type="submit"
        variant="primary"
        icon="plus"
        loading={plateReadings.busy}
        disabled={typed === ''}
        data-testid="draw-plate-save"
      >
        {add.label}
      </Button>
    </div>
  </form>
</Modal>
