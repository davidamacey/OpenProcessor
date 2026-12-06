<script lang="ts">
  /**
   * "Remove all plate text", under the plate switch of Settings, Privacy: the button that removes
   * every stored reading (the ones a person typed included) while plate reading is off. It asks
   * first, in the served words, and answers in the server's own sentence on a refusal (reading
   * still on, another text job running). The button is absent while reading is on: turning it off
   * already removes the text, and this one is for what remains.
   */
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import Button from '$components/ui/Button.svelte';
  import { apiErrorText } from '$lib/api_errors';
  import { purgePlateText } from '$lib/api_libraryPlateAdmin';
  import { identityTextWords as words } from '$lib/identityText/wordsStore.svelte';
  import { newUuid } from '$lib/uuid';
  import { toastStore } from '$stores/toast.svelte';

  let confirming = $state(false);
  let busy = $state(false);
  let error = $state<string | null>(null);
  /** One key per click: a retry of a failed click is the same request, a new click a new one. */
  let key = newUuid();
  const remove = $derived(words.control('remove_all'));

  async function confirm(): Promise<void> {
    busy = true;
    error = null;
    try {
      await purgePlateText(key);
      key = newUuid();
      confirming = false;
      toastStore.success(`${remove.label}: started`);
    } catch (e) {
      error = apiErrorText(e);
    } finally {
      busy = false;
    }
  }
</script>

<div class="mt-2" data-testid="plate-remove">
  <Button
    variant="ghost"
    icon="trash"
    class="touch:min-h-11"
    data-testid="plate-remove-open"
    onclick={() => {
      error = null;
      confirming = true;
    }}
  >
    {remove.label}
  </Button>
</div>

{#if confirming}
  <ConfirmDialog
    title={remove.label}
    confirmLabel={remove.label}
    danger
    {busy}
    onconfirm={() => void confirm()}
    oncancel={() => (confirming = false)}
  >
    <p class="text-body text-fg-1">{remove.help}</p>
    {#if error}
      <p
        class="mt-2 text-meta text-danger-text"
        role="alert"
        data-testid="plate-remove-error"
      >
        {error}
      </p>
    {/if}
  </ConfirmDialog>
{/if}
