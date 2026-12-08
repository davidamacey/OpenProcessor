<script lang="ts">
  /**
   * "Find near copies again": starts the duplicate run, which is what makes the stacks, and
   * follows its job. It is the duplicates screen's own controller, so a refusal reads as that
   * screen shows it. `onfound` re-reads the screen after a finished run.
   */
  import Button from '$components/ui/Button.svelte';
  import { createNearDupPageController } from '$lib/nearDup/nearDupPageController.svelte';

  interface Props {
    onfound: () => void;
    variant?: 'primary' | 'secondary';
    label?: string;
  }
  let {
    onfound,
    variant = 'secondary',
    label = 'Find near copies again',
  }: Props = $props();

  const ctl = createNearDupPageController();
  $effect(() => () => ctl.dispose());

  async function run(): Promise<void> {
    await ctl.startRun('image', 'full', 'status');
    if (!ctl.runError) onfound();
  }
</script>

<div class="flex flex-col items-start gap-1" data-testid="find-near-copies">
  <Button
    {variant}
    icon="refresh-cw"
    loading={ctl.busyLevel !== null}
    title="Group photos that are near copies of each other again"
    onclick={() => void run()}
  >
    {label}
  </Button>
  {#if ctl.runMessage}
    <p class="text-meta text-fg-2" role="status">{ctl.runMessage}</p>
  {/if}
  {#if ctl.runError}
    <p class="text-meta text-danger-text" role="alert">{ctl.runError}</p>
  {/if}
</div>
