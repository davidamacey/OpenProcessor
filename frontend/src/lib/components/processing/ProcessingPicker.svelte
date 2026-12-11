<script lang="ts">
  /**
   * The Processing choice as the server serves it: preset cards first, a Custom list with one
   * switch per stage, the warnings for what the choice costs, the switches that live in other
   * sections, and what always runs. Every sentence, row and warning comes from the served view
   * (`editor.shown`); a pick or a toggle only asks the editor for a preview.
   */
  import { resolve } from '$app/paths';
  import Disclosure from '$components/ui/Disclosure.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import Section from '$components/ui/Section.svelte';
  import type { LinkedSwitch } from '$contracts/ts/curationWire';
  import { projectHref, type ProjectSubPath } from '$lib/projectPaths';
  import type { ProcessingEditor } from '$lib/processing/processingController.svelte';
  import PresetCard from './PresetCard.svelte';
  import ProcessingEffects from './ProcessingEffects.svelte';
  import StageRow from './StageRow.svelte';

  let { editor }: { editor: ProcessingEditor } = $props();

  const view = $derived(editor.shown);
  const labels = $derived(
    Object.fromEntries((view?.stage_rows ?? []).map((r) => [r.stage, r.label])),
  );
  const cards = $derived((editor.view?.presets ?? []).filter((p) => p.name !== 'custom'));
  const custom = $derived(view?.preset === 'custom' || editor.draft?.stages != null);

  /** Where a linked switch is changed: the served section key mapped to this app's page. */
  function linkedPath(item: LinkedSwitch): ProjectSubPath | null {
    if (item.section === 'vlm') return '/settings/models';
    if (item.section === 'identity_text')
      return view?.kind === 'library' ? '/library/settings' : '/identity_text';
    return null;
  }
  function hrefOf(item: LinkedSwitch): string | null {
    const path = linkedPath(item);
    if (!path) return null;
    try {
      return projectHref(path);
    } catch {
      return null;
    }
  }
</script>

{#if view}
  <div data-testid="processing-picker">
    <Section
      title="Presets"
      description="Pick what new photos go through. Photos stored earlier keep their data."
    >
      <div class="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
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
    </Section>

    <Section title="Custom" description="Choose each stage yourself.">
      <Disclosure
        open={custom}
        data-testid="processing-custom"
        summaryClass="text-body text-fg-1"
      >
        {#snippet summary()}
          <span>Stages</span>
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
    </Section>

    {#if editor.refusal}
      <p
        class="mb-6 flex items-start gap-2 rounded border border-danger-line bg-danger-soft px-3 py-2 text-body text-danger-text"
        role="alert"
        data-testid="processing-refusal"
      >
        <Icon name="circle-alert" size={16} class="mt-0.5" />
        {editor.refusal}
      </p>
    {/if}

    {#if editor.warnings.length > 0}
      <Section title="What this costs" description="Effects on new photos.">
        <ProcessingEffects effects={view.effects} />
      </Section>
    {/if}

    {#if view.staged}
      <p class="mb-6 text-meta text-fg-2" data-testid="processing-staged">
        Faces and text are read in a follow-up pass after the photos are stored.
      </p>
    {/if}

    <Section title="Set elsewhere" description="Switches that live in other sections.">
      <ul class="flex flex-col gap-2" data-testid="processing-linked">
        {#each view.linked as item (item.key)}
          <li class="text-body text-fg-1" data-testid="processing-linked-{item.key}">
            {item.sentence}
            {#if item.on !== null}
              <span class="text-meta text-fg-3">({item.on ? 'on' : 'off'})</span>
            {/if}
            {#if hrefOf(item)}
              <a class="ml-1 text-meta underline" href={resolve(hrefOf(item) as '/')}>
                Open
              </a>
            {/if}
          </li>
        {/each}
      </ul>
    </Section>

    <Section title="Always runs" description="These parts are not optional.">
      <ul class="flex flex-wrap gap-2" data-testid="processing-always">
        {#each view.always as part (part.key)}
          <li class="chip" data-testid="processing-always-{part.key}">{part.label}</li>
        {/each}
      </ul>
    </Section>
  </div>
{/if}
