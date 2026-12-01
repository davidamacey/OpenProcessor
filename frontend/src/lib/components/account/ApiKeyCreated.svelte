<script lang="ts">
  /**
   * The one time a new key's secret is shown, with Copy and the served warning that it will not
   * be shown again. The secret lives in this dialog's props only: closing it drops it, and no
   * store or list ever holds it.
   */
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import type { ApiKeyCreated } from '$lib/api_account';
  import { toastStore } from '$stores/toast.svelte';

  interface Props {
    created: ApiKeyCreated;
    onclose: () => void;
  }
  let { created, onclose }: Props = $props();

  async function copy(): Promise<void> {
    try {
      await navigator.clipboard.writeText(created.secret);
      toastStore.success('Key copied');
    } catch {
      toastStore.error('The key could not be copied. Select it and copy it by hand.');
    }
  }
</script>

<Modal label="Your new API key" {onclose}>
  <h2 class="mb-1 text-title font-semibold text-fg-1">Your new API key</h2>
  <p class="mb-3 text-body text-fg-2">{created.key.name}</p>
  <div class="mb-3 flex items-center gap-2">
    <code
      class="min-w-0 flex-1 rounded-control border border-line bg-surface-2 p-2 text-meta break-all text-fg-1"
      data-testid="api-key-secret"
    >
      {created.secret}
    </code>
    <Button
      icon="copy"
      aria-label="Copy the key"
      onclick={() => void copy()}
      data-testid="api-key-copy"
    />
  </div>
  <p
    class="mb-4 rounded-control border border-warn-line bg-warn-soft p-2 text-body text-warn-text"
    data-testid="api-key-warning"
  >
    {created.warning}
  </p>
  <div class="flex justify-end">
    <Button variant="primary" onclick={onclose} data-testid="api-key-done">Done</Button>
  </div>
</Modal>
