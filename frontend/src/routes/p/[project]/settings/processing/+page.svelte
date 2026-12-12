<script lang="ts">
  /**
   * `/settings/processing`: which stages new photos go through, for a library and a workspace
   * alike. The page loads the served view, asks the server to preview each change, and saves
   * only after a confirm that lists the served effects. A library also gets the video section,
   * which saves on its own. The words and the rules are the server's; nothing here decides a
   * dependency.
   */
  import { onMount } from 'svelte';
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import BackfillSteps from '$components/processing/BackfillSteps.svelte';
  import ProcessingEffects from '$components/processing/ProcessingEffects.svelte';
  import ProcessingPicker from '$components/processing/ProcessingPicker.svelte';
  import VideoProcessing from '$components/processing/VideoProcessing.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import SaveBar from '$components/ui/SaveBar.svelte';
  import Section from '$components/ui/Section.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { BackfillRunner } from '$lib/processing/backfillRunner.svelte';
  import { ProcessingEditor } from '$lib/processing/processingController.svelte';
  import { keyboardStore } from '$stores/keyboard.svelte';
  import { toastStore } from '$stores/toast.svelte';

  $effect(() => {
    keyboardStore.setScope('settings');
  });

  const editor = new ProcessingEditor();
  const runner = new BackfillRunner();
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

  async function doSave(): Promise<void> {
    const ok = await editor.save();
    confirming = false;
    if (ok) toastStore.success('Processing saved');
  }
</script>

<div class="flex flex-col gap-4">
  <PageHeader
    title="Processing"
    description="Which stages new photos go through. Turning a stage off saves time and space; photos stored earlier keep what they have."
  />

  {#if editor.loading}
    <div data-testid="processing-loading" class="flex flex-col gap-3">
      <Skeleton block class="h-24 w-full" />
      <Skeleton block class="h-24 w-full" />
    </div>
  {:else if editor.loadError}
    <ErrorState
      title="Processing did not load"
      error={editor.loadError}
      onretry={() => void editor.reload()}
    />
  {:else}
    <ProcessingPicker {editor} />

    {#if editor.conflict}
      <div
        class="space-y-2 rounded border border-warn-line bg-warn-soft p-3 text-body text-warn-text"
        data-testid="processing-conflict"
      >
        <p>{editor.saveError}</p>
        <button
          type="button"
          class="btn btn-sm"
          data-testid="processing-reload"
          onclick={() => void editor.reload()}
        >
          Reload
        </button>
      </div>
    {:else if editor.saveError}
      <p
        class="text-body text-danger-text"
        role="alert"
        data-testid="processing-save-error"
      >
        {editor.saveError}
      </p>
    {/if}

    {#if editor.backfill.length > 0 && editor.view}
      <Section
        title="Photos stored earlier"
        description="You turned stages on. Run each one to fill it for the photos stored while it was off."
      >
        <BackfillSteps steps={editor.backfill} {runner} />
      </Section>
    {/if}

    {#if editor.view?.kind === 'library'}
      <VideoProcessing />
    {/if}

    <SaveBar
      dirty={editor.dirty}
      saving={editor.saving}
      blockedReason={editor.refusal ??
        (editor.previewing ? 'The server is checking this choice.' : undefined)}
      message="You changed what new photos go through."
      onsave={() => (confirming = true)}
      ondiscard={() => editor.discard()}
    />
  {/if}
</div>

{#if confirming}
  <ConfirmDialog
    title="Save the processing choice?"
    confirmLabel="Save"
    busy={editor.saving}
    onconfirm={() => void doSave()}
    oncancel={() => (confirming = false)}
  >
    <p class="text-body text-fg-2">New photos will go through the chosen stages.</p>
    <div class="mt-2" data-testid="processing-confirm-effects">
      <ProcessingEffects effects={editor.shown?.effects ?? []} />
    </div>
  </ConfirmDialog>
{/if}
