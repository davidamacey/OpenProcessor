<script lang="ts">
  /**
   * The one time a setup link is shown, with Copy, the day it stops working and the served
   * sentence that it will not be shown again. The link lives in this dialog's props only:
   * closing it drops it, and no list or store ever holds it.
   */
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import { formatInstant } from '$lib/format/date';
  import { toastStore } from '$stores/toast.svelte';

  interface Props {
    /** Whom the link is for. */
    person: string;
    link: string;
    expiresAt: string;
    warning: string;
    onclose: () => void;
  }
  let { person, link, expiresAt, warning, onclose }: Props = $props();

  async function copy(): Promise<void> {
    try {
      await navigator.clipboard.writeText(link);
      toastStore.success('Link copied');
    } catch {
      toastStore.error('The link could not be copied. Select it and copy it by hand.');
    }
  }
</script>

<Modal label="Setup link for {person}" {onclose}>
  <h2 class="mb-1 text-title font-semibold text-fg-1">Setup link for {person}</h2>
  <p class="mb-3 text-body text-fg-2">
    Give {person} this link. They choose how to sign in on it. It stops working on
    <span class="tabular-nums" data-testid="setup-link-expires">
      {formatInstant(expiresAt)}
    </span>.
  </p>
  <div class="mb-3 flex items-center gap-2">
    <code
      class="min-w-0 flex-1 rounded-control border border-line bg-surface-2 p-2 text-meta break-all text-fg-1"
      data-testid="setup-link"
    >
      {link}
    </code>
    <Button
      icon="copy"
      aria-label="Copy the link"
      onclick={() => void copy()}
      data-testid="setup-link-copy"
    />
  </div>
  <p
    class="mb-4 rounded-control border border-warn-line bg-warn-soft p-2 text-body text-warn-text"
    data-testid="setup-link-warning"
  >
    {warning}
  </p>
  <div class="flex justify-end">
    <Button variant="primary" onclick={onclose} data-testid="setup-link-done">
      Done
    </Button>
  </div>
</Modal>
