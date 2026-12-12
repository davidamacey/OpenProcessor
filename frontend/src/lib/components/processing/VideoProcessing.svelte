<script lang="ts">
  /**
   * The video section of the Processing page, for a library: which tasks run on its videos, with
   * which detector and still interval, as the server serves it. It has its own Save, because a
   * video choice and a photo choice are two settings. Every sentence, row, warning and option
   * comes from the served view (`editor.shown`); a pick only asks the editor for a preview, and
   * a refused choice shows the served sentence and turns Save off. A saved choice affects videos
   * analyzed from now on.
   */
  import { onMount } from 'svelte';
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import Section from '$components/ui/Section.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { VideoBackfillRunner } from '$lib/processing/videoBackfillRunner.svelte';
  import { VideoProcessingEditor } from '$lib/processing/videoProcessingController.svelte';
  import { toastStore } from '$stores/toast.svelte';
  import ProcessingEffects from './ProcessingEffects.svelte';
  import VideoBackfillSteps from './VideoBackfillSteps.svelte';
  import VideoChoiceFields from './VideoChoiceFields.svelte';

  let { editor = new VideoProcessingEditor() }: { editor?: VideoProcessingEditor } =
    $props();
  const runner = new VideoBackfillRunner();
  let confirming = $state(false);

  onMount(() => {
    const ctl = new AbortController();
    void editor.load(ctl.signal);
    return () => {
      ctl.abort();
      editor.dispose();
      runner.dispose();
    };
  });

  const view = $derived(editor.shown);

  async function doSave(): Promise<void> {
    const ok = await editor.save();
    confirming = false;
    if (ok) toastStore.success('Video processing saved');
  }
</script>

<Section
  title="Videos"
  description="Which tasks run on the library's videos. A saved choice applies to videos analyzed from now on; results stored earlier are never changed."
>
  <div class="flex flex-col gap-4" data-testid="video-processing">
    {#if editor.loading}
      <div data-testid="video-processing-loading">
        <Skeleton block class="h-24 w-full" />
      </div>
    {:else if editor.loadError}
      <ErrorState
        title="Video processing did not load"
        error={editor.loadError}
        onretry={() => void editor.reload()}
      />
    {:else if view}
      <VideoChoiceFields {editor} />

      {#if view.waiting.length > 0}
        <ul class="flex flex-col gap-1" data-testid="video-waiting">
          {#each view.waiting as w (w.reason)}
            <li class="flex items-start gap-2 text-meta text-warn-text">
              <Icon name="triangle-alert" size={14} class="mt-0.5 shrink-0" />
              {w.sentence}
            </li>
          {/each}
        </ul>
      {/if}

      {#if editor.conflict}
        <div
          class="space-y-2 rounded border border-warn-line bg-warn-soft p-3 text-body text-warn-text"
          data-testid="video-processing-conflict"
        >
          <p>{editor.saveError}</p>
          <Button size="sm" onclick={() => void editor.reload()}>Reload</Button>
        </div>
      {:else if editor.saveError}
        <p
          class="text-body text-danger-text"
          role="alert"
          data-testid="video-processing-save-error"
        >
          {editor.saveError}
        </p>
      {/if}

      <div
        class="flex flex-wrap items-center gap-2"
        data-testid="video-processing-actions"
      >
        <Button
          variant="primary"
          disabled={!editor.dirty ||
            editor.saving ||
            !!editor.refusal ||
            editor.previewing}
          disabledReason={editor.refusal ??
            (editor.previewing
              ? 'The server is checking this choice.'
              : 'There are no changes to save.')}
          loading={editor.saving}
          onclick={() => (confirming = true)}
        >
          Save video choice
        </Button>
        {#if editor.dirty}
          <Button disabled={editor.saving} onclick={() => editor.discard()}>
            Discard
          </Button>
        {/if}
      </div>

      {#if editor.backfill.length > 0}
        <div class="flex flex-col gap-2" data-testid="video-backfill">
          <p class="text-meta text-fg-2">
            You turned tasks on. Run each one to fill it for the videos analyzed while it
            was off.
          </p>
          <VideoBackfillSteps steps={editor.backfill} {runner} />
        </div>
      {/if}
    {/if}
  </div>
</Section>

{#if confirming}
  <ConfirmDialog
    title="Save the video choice?"
    confirmLabel="Save"
    busy={editor.saving}
    onconfirm={() => void doSave()}
    oncancel={() => (confirming = false)}
  >
    <p class="text-body text-fg-2">
      Videos analyzed from now on will run the chosen tasks.
    </p>
    <div class="mt-2" data-testid="video-processing-confirm-effects">
      <ProcessingEffects effects={editor.shown?.effects ?? []} />
    </div>
  </ConfirmDialog>
{/if}
