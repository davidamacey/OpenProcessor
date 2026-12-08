<script lang="ts">
  /**
   * Runs a library stage again for the photos that miss it. The count is served.
   */
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import type { QueueStage } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { plural } from '$lib/format/plural';

  interface Props {
    stage: QueueStage;
    onrun: () => Promise<void>;
    onclose: () => void;
  }
  let { stage, onrun, onclose }: Props = $props();

  let busy = $state(false);
  let error = $state<string | null>(null);

  async function run(): Promise<void> {
    if (busy) return;
    busy = true;
    error = null;
    try {
      await onrun();
      onclose();
    } catch (e) {
      error = apiErrorText(e);
    } finally {
      busy = false;
    }
  }
</script>

<Modal
  label={`Run ${stage.label} again`}
  onclose={busy ? undefined : onclose}
  data-testid="stage-dialog"
>
  <h2 class="mb-2 text-title font-semibold text-fg-1">Run {stage.label} again</h2>
  <p class="mb-3 text-body text-fg-2" data-testid="stage-count">
    This runs {stage.label} on the photos that miss it: {plural(
      stage.n_missing,
      'photo',
    )}.
  </p>
  {#if error}
    <p class="mb-3 text-body text-danger-text" role="alert" data-testid="stage-error">
      {error}
    </p>
  {/if}
  <div class="flex justify-end gap-2">
    <Button onclick={onclose} disabled={busy}>Cancel</Button>
    <Button
      variant="primary"
      loading={busy}
      data-testid="stage-confirm"
      onclick={() => void run()}
    >
      Run {stage.label}
    </Button>
  </div>
</Modal>
