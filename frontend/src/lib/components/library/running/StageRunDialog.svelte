<script lang="ts">
  /**
   * Runs a library stage again: for the photos that miss it, or for all of them. The counts are
   * served; running for all asks once and sends the count shown back, so a library that changed
   * meanwhile is refused instead of run on a different number.
   */
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import type { QueueStage, StageRunRequest } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { formatCount } from '$lib/format/count';
  import { plural } from '$lib/format/plural';

  interface Props {
    stage: QueueStage;
    onrun: (body: StageRunRequest) => Promise<void>;
    onclose: () => void;
  }
  let { stage, onrun, onclose }: Props = $props();

  let scope = $state<'missing' | 'all'>('missing');
  let busy = $state(false);
  let error = $state<string | null>(null);

  const count = $derived(scope === 'all' ? stage.n_all : stage.n_missing);

  async function run(): Promise<void> {
    if (busy) return;
    busy = true;
    error = null;
    try {
      await onrun(
        scope === 'all'
          ? { scope, confirm_count: stage.n_all }
          : { scope, confirm_count: null },
      );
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
  <fieldset class="mb-3 flex flex-col gap-2" disabled={busy}>
    <legend class="mb-1 text-meta text-fg-2">Which photos</legend>
    {#if stage.scopes.includes('missing')}
      <label class="flex items-start gap-2 text-body text-fg-1 touch:min-h-11">
        <input
          type="radio"
          name="scope"
          class="mt-1"
          data-testid="stage-scope-missing"
          checked={scope === 'missing'}
          onchange={() => (scope = 'missing')}
        />
        <span>
          Only the photos that miss it
          <span class="block text-meta text-fg-3">
            {plural(stage.n_missing, 'photo')}
          </span>
        </span>
      </label>
    {/if}
    {#if stage.scopes.includes('all')}
      <label class="flex items-start gap-2 text-body text-fg-1 touch:min-h-11">
        <input
          type="radio"
          name="scope"
          class="mt-1"
          data-testid="stage-scope-all"
          checked={scope === 'all'}
          onchange={() => (scope = 'all')}
        />
        <span>
          All photos
          <span class="block text-meta text-fg-3">{plural(stage.n_all, 'photo')}</span>
        </span>
      </label>
    {/if}
  </fieldset>
  <p class="mb-3 text-body text-fg-2" data-testid="stage-count">
    This runs {stage.label} on {formatCount(count)}
    {count === 1 ? 'photo' : 'photos'}.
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
