<script lang="ts">
  /**
   * The one time a link's address is shown. Only the key's hash is stored, so the address cannot
   * be read again: the served sentence says so, and Copy is the way to keep it. The same view
   * shows a rotated link's new address.
   */
  import Button from '$components/ui/Button.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import type { ShareLinkCreated } from '$contracts/ts/libraryWire';
  import { toastStore } from '$stores/toast.svelte';

  interface Props {
    created: ShareLinkCreated;
    ondone: () => void;
  }
  let { created, ondone }: Props = $props();

  let copied = $state(false);

  async function copy(): Promise<void> {
    try {
      await navigator.clipboard.writeText(created.url);
      copied = true;
      toastStore.success('Address copied');
    } catch {
      toastStore.error('The address could not be copied. Select it and copy it by hand.');
    }
  }
</script>

<div class="flex flex-col gap-3" data-testid="link-created">
  <p class="text-body text-fg-1" data-testid="link-created-sentence">
    {created.sentence}
  </p>
  {#if created.warning}
    <p
      class="flex items-start gap-2 rounded-control border border-warn-line bg-warn-soft p-3 text-meta text-warn-text"
      role="alert"
      data-testid="link-created-warning"
    >
      <Icon name="triangle-alert" size={16} class="mt-0.5 shrink-0" />
      {created.warning}
    </p>
  {/if}
  <div class="flex gap-2">
    <input
      class="input min-w-0 flex-1"
      type="text"
      readonly
      value={created.url}
      aria-label="The link's address"
      onfocus={(e) => e.currentTarget.select()}
      data-testid="link-created-url"
    />
    <Button
      variant="primary"
      icon={copied ? 'check' : 'copy'}
      class="touch:min-h-11"
      data-testid="link-created-copy"
      onclick={() => void copy()}
    >
      Copy
    </Button>
  </div>
  <div class="flex justify-end">
    <Button class="touch:min-h-11" data-testid="link-created-done" onclick={ondone}>
      Done
    </Button>
  </div>
</div>
