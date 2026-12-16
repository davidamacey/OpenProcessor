<script lang="ts">
  /**
   * The fields of a video choice, drawn from the editor's served view: preset cards, the task
   * list, the detector and its classes, the still interval, keep stills, the served refusal
   * and the served effects and not-followed lines. The Processing page and the "Analyze again
   * with" dialog both show them, each with its own buttons. Every word comes from the view; a pick
   * only asks the editor for a preview.
   */
  import Disclosure from '$components/ui/Disclosure.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import type { VideoProcessingEditor } from '$lib/processing/videoProcessingController.svelte';
  import DetectorPicker from './DetectorPicker.svelte';
  import IntervalPicker from './IntervalPicker.svelte';
  import PresetCard from './PresetCard.svelte';
  import ProcessingEffects from './ProcessingEffects.svelte';
  import StageRow from './StageRow.svelte';

  let { editor }: { editor: VideoProcessingEditor } = $props();
  const keepId = $props.id();

  const view = $derived(editor.shown);
  const labels = $derived(
    Object.fromEntries((view?.stage_rows ?? []).map((r) => [r.stage, r.label])),
  );
  const cards = $derived((editor.view?.presets ?? []).filter((p) => p.name !== 'custom'));
  const custom = $derived(view?.preset === 'custom' || editor.draft?.stages != null);
</script>

{#if view}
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
      moreNotListed={view.more_not_listed}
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
{/if}
