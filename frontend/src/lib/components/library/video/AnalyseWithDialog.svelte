<script lang="ts">
  /**
   * "Analyze again with...": analyze the chosen videos again with the library's default tasks or a
   * set picked here (the fields of the Processing page's Videos section). The server counts the
   * videos and lists the stored results a run would replace or drop; when it lists any, the next
   * step shows those rows and asks again before anything is sent with the losses confirmed.
   * Every sentence, count and row is the server's.
   */
  import { onMount, untrack } from 'svelte';
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import Segmented from '$components/ui/Segmented.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import VideoChoiceFields from '$components/processing/VideoChoiceFields.svelte';
  import type {
    LibrarySelection,
    VideoAnalyseSkipped,
    VideoAnalyseStarted,
  } from '$contracts/ts/libraryWire';
  import { plural } from '$lib/format/plural';
  import { AnalyseWith, type AnalyseMode } from '$lib/library/analyseWith.svelte';
  import { toastStore } from '$stores/toast.svelte';

  interface Props {
    /** The videos, as the one selection the server takes. */
    part: LibrarySelection;
    onclose: () => void;
    /** Called with the server's answer once a run was started, before the dialog closes. */
    onstarted?: (answer: VideoAnalyseStarted | VideoAnalyseSkipped) => void;
    /** The controller, replaceable in tests. */
    analyse?: AnalyseWith;
  }
  let { part, onclose, onstarted, analyse = new AnalyseWith(part) }: Props = $props();

  const key = $derived(JSON.stringify(analyse.body()));

  $effect(() => {
    void key;
    untrack(() => analyse.refreshPreview());
  });

  $effect(() => {
    const started = analyse.started;
    if (!started) return;
    untrack(() => {
      toastStore.success(
        started.videos > 0
          ? `Analysis started for ${plural(started.videos, 'video')}`
          : 'No video was analyzed again',
      );
      onstarted?.(started);
      onclose();
    });
  });

  onMount(() => () => analyse.dispose());

  function pick(mode: string): void {
    analyse.setMode(mode as AnalyseMode);
    if (mode === 'custom' && !analyse.editor.view) void analyse.editor.load();
  }
</script>

<Modal
  label="Analyze again with"
  onclose={analyse.starting ? undefined : onclose}
  panelClass="max-h-[90vh] w-full max-w-2xl overflow-y-auto rounded-modal border border-line bg-surface-3 p-5 shadow-e3"
  data-testid="analyse-dialog"
>
  <h2 class="text-title font-semibold text-fg-1">Analyze again with...</h2>

  {#if analyse.step === 'confirm'}
    <p class="mt-1 mb-3 text-meta text-fg-2">
      This would replace or drop results already stored. Nothing changes until you
      confirm.
    </p>
    <ul class="flex flex-col gap-2" data-testid="analyse-losses">
      {#each analyse.losses as loss (loss.kind + loss.stage)}
        <li
          class="flex items-start gap-2 rounded border border-warn-line bg-warn-soft px-3 py-2 text-body text-warn-text"
          data-testid="analyse-loss-{loss.kind}-{loss.stage}"
        >
          <Icon name="triangle-alert" size={16} class="mt-0.5 shrink-0" />
          {loss.sentence}
        </li>
      {/each}
    </ul>
    {#if analyse.error}
      <p class="mt-3 text-body text-danger-text" role="alert" data-testid="analyse-error">
        {analyse.error}
      </p>
    {/if}
    <div class="mt-4 flex flex-wrap justify-end gap-2">
      <Button
        class="touch:min-h-11"
        disabled={analyse.starting}
        data-testid="analyse-back"
        onclick={() => analyse.back()}
      >
        Change the choice
      </Button>
      <Button
        variant="danger"
        class="touch:min-h-11"
        loading={analyse.starting}
        data-testid="analyse-confirm"
        onclick={() => void analyse.confirm()}
      >
        Replace and analyze
      </Button>
    </div>
  {:else}
    <p class="mt-1 mb-4 text-meta text-fg-2">
      Choose the tasks to run on the selected videos. Your originals are never changed.
    </p>
    <div class="flex flex-col gap-4">
      <Segmented
        label="Tasks"
        showLabel
        value={analyse.mode}
        options={[
          { value: 'default', label: 'Library default' },
          { value: 'custom', label: 'Choose tasks' },
        ]}
        onchange={pick}
      />

      {#if analyse.mode === 'custom'}
        {#if analyse.editor.loadError}
          <ErrorState
            title="Video tasks did not load"
            error={analyse.editor.loadError}
            onretry={() => void analyse.editor.reload()}
          />
        {:else if analyse.editor.loading || !analyse.editor.shown}
          <div data-testid="analyse-loading"><Skeleton lines={4} /></div>
        {:else}
          <div class="flex flex-col gap-4" data-testid="analyse-fields">
            <VideoChoiceFields editor={analyse.editor} />
          </div>
        {/if}
      {/if}

      <div class="text-body" role="status" data-testid="analyse-preview">
        {#if analyse.refusal}
          <p class="text-danger-text" role="alert" data-testid="analyse-refusal">
            {analyse.refusal}
          </p>
        {:else if analyse.previewing || !analyse.preview}
          <Skeleton lines={1} />
        {:else}
          <p class="text-fg-1">
            {plural(analyse.preview.videos, 'video')} would be analyzed again.
          </p>
        {/if}
      </div>

      {#if analyse.error}
        <p class="text-body text-danger-text" role="alert" data-testid="analyse-error">
          {analyse.error}
        </p>
      {/if}
    </div>
    <div class="mt-4 flex flex-wrap justify-end gap-2">
      <Button class="touch:min-h-11" disabled={analyse.starting} onclick={onclose}>
        Cancel
      </Button>
      <Button
        variant="primary"
        icon="refresh-cw"
        class="touch:min-h-11"
        disabled={!analyse.canStart}
        loading={analyse.starting}
        data-testid="analyse-start"
        onclick={() => void analyse.start()}
      >
        Analyze
      </Button>
    </div>
  {/if}
</Modal>
