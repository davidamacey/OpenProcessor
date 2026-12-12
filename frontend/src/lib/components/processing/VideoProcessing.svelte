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
  import Disclosure from '$components/ui/Disclosure.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import Section from '$components/ui/Section.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { VideoProcessingEditor } from '$lib/processing/videoProcessingController.svelte';
  import { toastStore } from '$stores/toast.svelte';
  import DetectorPicker from './DetectorPicker.svelte';
  import IntervalPicker from './IntervalPicker.svelte';
  import PresetCard from './PresetCard.svelte';
  import ProcessingEffects from './ProcessingEffects.svelte';
  import StageRow from './StageRow.svelte';

  let { editor = new VideoProcessingEditor() }: { editor?: VideoProcessingEditor } =
    $props();
  let confirming = $state(false);
  const keepId = $props.id();

  onMount(() => {
    const ctl = new AbortController();
    void editor.load(ctl.signal);
    return () => {
      ctl.abort();
      editor.dispose();
    };
  });

  const view = $derived(editor.shown);
  const labels = $derived(
    Object.fromEntries((view?.stage_rows ?? []).map((r) => [r.stage, r.label])),
  );
  const cards = $derived((editor.view?.presets ?? []).filter((p) => p.name !== 'custom'));
  const custom = $derived(view?.preset === 'custom' || editor.draft?.stages != null);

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
      <div class="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
        {#each cards as preset (preset.name)}
          <PresetCard
            {preset}
            {labels}
            selected={view.preset === preset.name}
            disabled={editor.saving}
            onpick={() => void editor.pickPreset(preset.name)}
          />
        {/each}
      </div>

      <Disclosure
        open={custom}
        data-testid="video-processing-custom"
        summaryClass="text-body text-fg-1"
      >
        {#snippet summary()}
          <span>Tasks</span>
        {/snippet}
        <div class="mt-2 divide-y divide-line rounded border border-line px-3">
          {#each view.stage_rows as row (row.stage)}
            <StageRow
              {row}
              {labels}
              checked={editor.stages?.[row.stage] ?? row.on}
              disabled={editor.saving}
              onchange={(on) => void editor.toggle(row.stage, on)}
            />
          {/each}
        </div>
      </Disclosure>

      {#if view.stages.detect}
        <DetectorPicker
          detectors={view.detectors}
          detector={view.detector}
          classes={view.classes}
          disabled={editor.saving}
          onpick={(model) => void editor.setDetector(model)}
          onclass={(name, on) => void editor.toggleClass(name, on)}
        />
      {/if}

      <IntervalPicker
        intervals={view.intervals}
        value={view.sample_every_s}
        disabled={editor.saving}
        onpick={(s) => void editor.setInterval(s)}
      />

      <label class="flex items-start gap-3 touch:min-h-11" for={keepId}>
        <input
          id={keepId}
          type="checkbox"
          class="mt-1"
          checked={view.keep_stills}
          disabled={editor.saving}
          data-testid="video-keep-stills"
          onchange={(e) => void editor.setKeepStills(e.currentTarget.checked)}
        />
        <span class="text-body text-fg-1">Keep stills for labeling</span>
      </label>

      {#if editor.refusal}
        <p
          class="flex items-start gap-2 rounded border border-danger-line bg-danger-soft px-3 py-2 text-body text-danger-text"
          role="alert"
          data-testid="video-processing-refusal"
        >
          <Icon name="circle-alert" size={16} class="mt-0.5" />
          {editor.refusal}
        </p>
      {/if}

      <ProcessingEffects effects={view.effects} />

      {#if view.not_followed.length > 0}
        <ul class="flex flex-col gap-1" data-testid="video-not-followed">
          {#each view.not_followed as sentence (sentence)}
            <li class="flex items-start gap-2 text-meta text-fg-2">
              <Icon name="info" size={14} class="mt-0.5 shrink-0" />
              {sentence}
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
