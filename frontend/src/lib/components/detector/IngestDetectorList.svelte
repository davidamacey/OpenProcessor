<!--
  The detectors of an ingest profile: add, remove and reorder (the up and down buttons;
  the one just pressed keeps the focus on the moved row, so Enter again moves it on), the first entry marked as the main detector, an output choice
  on every later entry, and the cost of the list as the backend words it. Nothing here decides
  a value: the output choices, the main output, the cap, the cost sentences and every issue are
  served; the list only shows them and reports each edit through its callbacks.
-->
<script lang="ts">
  import { tick } from 'svelte';
  import ConfigIssueList from '$components/config/ConfigIssueList.svelte';
  import Badge from '$components/ui/Badge.svelte';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { ValidationIssue } from '$lib/types_config';
  import type {
    IngestDetectorOutput,
    IngestDetectorSpec,
    IngestProfileCost,
    IngestProfileFieldSchema,
  } from '$lib/types_detector';
  import type { Choice } from '$lib/types_profiles';

  interface Props {
    view: 'loading' | 'error' | 'ready';
    error?: string | null;
    onretry?: () => void;
    detectors?: IngestDetectorSpec[];
    /** The served `output` rows of the main and the later scope. */
    mainOutputRow?: IngestProfileFieldSchema | null;
    laterOutputRow?: IngestProfileFieldSchema | null;
    /** The served cap on the list. */
    maxDetectors?: number | null;
    modelChoices?: Choice[];
    modelError?: string | null;
    cost?: IngestProfileCost | null;
    /** The served report's issues, errors first. */
    issues?: ValidationIssue[];
    editable?: boolean;
    saveState?: 'idle' | 'unsaved' | 'saving' | 'saved';
    onadd?: (model: string) => void;
    onremove?: (index: number) => void;
    onmove?: (index: number, to: number) => void;
    onoutput?: (index: number, output: IngestDetectorOutput) => void;
  }

  let {
    view,
    error = null,
    onretry,
    detectors = [],
    mainOutputRow = null,
    laterOutputRow = null,
    maxDetectors = null,
    modelChoices = [],
    modelError = null,
    cost = null,
    issues = [],
    editable = false,
    saveState = 'idle',
    onadd,
    onremove,
    onmove,
    onoutput,
  }: Props = $props();

  let chosen = $state('');
  let list: HTMLElement | undefined = $state();

  const listed = $derived(new Set(detectors.map((d) => d.model)));
  const addable = $derived(modelChoices.filter((c) => !listed.has(c.id)));
  const atCap = $derived(maxDetectors != null && detectors.length >= maxDetectors);
  const capText = $derived(
    atCap
      ? `This deployment allows at most ${maxDetectors} detectors in a profile. Remove one to add another.`
      : null,
  );
  const mainOutput = $derived(
    typeof mainOutputRow?.default === 'string' ? mainOutputRow.default : null,
  );

  function issuesOf(index: number): ValidationIssue[] {
    return issues.filter((i) => i.field?.startsWith(`detectors[${index}]`));
  }
  const otherIssues = $derived(
    issues.filter(
      (i) => !detectors.some((_, n) => i.field?.startsWith(`detectors[${n}]`)),
    ),
  );

  function words(id: string): string {
    return id.charAt(0).toUpperCase() + id.slice(1);
  }

  function add(): void {
    if (chosen === '') return;
    onadd?.(chosen);
    chosen = '';
  }

  async function move(index: number, to: number, focus: 'up' | 'down'): Promise<void> {
    if (to < 0 || to >= detectors.length) return;
    onmove?.(index, to);
    await tick();
    const row = list?.querySelectorAll('[data-testid="detector-row"]')[to];
    const buttons = [focus, focus === 'up' ? 'down' : 'up'].map((k) =>
      row?.querySelector<HTMLButtonElement>(`[data-move="${k}"]`),
    );
    buttons.find((b) => b && !b.disabled)?.focus();
  }

  const STATUS: Record<'unsaved' | 'saving' | 'saved', string> = {
    unsaved: 'Unsaved changes',
    saving: 'Saving the profile',
    saved: 'Saved',
  };
</script>

<section
  class="flex flex-col gap-3"
  aria-labelledby="detector-list-title"
  data-testid="detector-list"
>
  <h2 id="detector-list-title" class="text-title font-semibold text-fg-1">Detectors</h2>

  {#if view === 'loading'}
    <Skeleton lines={4} />
  {:else if view === 'error'}
    <ErrorState title="Could not load the profile" message={error ?? ''} {onretry} />
  {:else}
    {#if laterOutputRow?.help}
      <p class="text-meta text-fg-3" data-testid="detector-output-help">
        {laterOutputRow.help}
      </p>
    {/if}

    {#if cost && detectors.length > 0}
      <div class="flex flex-col gap-2" data-testid="detector-cost">
        <p class="text-body text-fg-2" data-testid="cost-sentence">
          {cost.cost_sentence}
        </p>
        {#if cost.main_change_sentence}
          <p
            class="flex items-start gap-2 rounded-card border border-warn/40 bg-warn/10 p-3 text-body text-warn-text"
            role="note"
            data-testid="main-change-sentence"
          >
            <Icon name="triangle-alert" size={16} class="mt-0.5" />
            <span>{cost.main_change_sentence}</span>
          </p>
        {/if}
      </div>
    {/if}

    {#if detectors.length === 0}
      <EmptyState
        title="This profile has no detectors"
        description="An ingest needs at least one detector. Choose one below and add it; it becomes the main detector."
        icon="scan"
      />
    {:else}
      <ol class="flex flex-col gap-2" bind:this={list} aria-busy={saveState === 'saving'}>
        {#each detectors as d, i (d.model)}
          {@const rowIssues = issuesOf(i)}
          <li
            class="surface flex flex-col gap-2 p-3"
            aria-label="{d.model}, detector {i + 1} of {detectors.length}"
            data-testid="detector-row"
            data-model={d.model}
            data-main={i === 0}
          >
            <div class="flex flex-wrap items-center justify-between gap-x-3 gap-y-2">
              <div class="flex min-w-0 items-center gap-x-3">
                <span class="w-6 shrink-0 text-right text-meta tabular-nums text-fg-3">
                  {i + 1}
                </span>
                <code class="min-w-0 break-all text-fg-1" data-testid="detector-model">
                  {d.model}
                </code>
                {#if i === 0}
                  <Badge tone="accent">Main detector</Badge>
                {/if}
              </div>
              <div class="flex items-center gap-2">
                <label class="flex items-center gap-2 text-meta text-fg-2">
                  Output
                  {#if i === 0}
                    <span class="text-fg-1" data-testid="detector-output-fixed">
                      {words(mainOutput ?? d.output)}
                    </span>
                  {:else}
                    <select
                      class="select-sm max-sm:min-h-11"
                      disabled={!editable}
                      value={d.output}
                      data-testid="detector-output"
                      onchange={(e) =>
                        onoutput?.(
                          i,
                          (e.currentTarget as HTMLSelectElement)
                            .value as IngestDetectorOutput,
                        )}
                    >
                      {#each laterOutputRow?.choices ?? [d.output] as c (c)}
                        <option value={c}>{words(c)}</option>
                      {/each}
                    </select>
                  {/if}
                </label>
                <span class="flex items-center gap-1">
                  <Button
                    size="sm"
                    variant="ghost"
                    icon="arrow-up"
                    class="max-sm:min-h-11 max-sm:min-w-11"
                    aria-label="Move {d.model} up"
                    title="Move up"
                    data-move="up"
                    disabled={!editable || i === 0}
                    onclick={() => void move(i, i - 1, 'up')}
                  />
                  <Button
                    size="sm"
                    variant="ghost"
                    icon="arrow-down"
                    class="max-sm:min-h-11 max-sm:min-w-11"
                    aria-label="Move {d.model} down"
                    title="Move down"
                    data-move="down"
                    disabled={!editable || i === detectors.length - 1}
                    onclick={() => void move(i, i + 1, 'down')}
                  />
                  <Button
                    size="sm"
                    variant="ghost"
                    icon="trash"
                    class="max-sm:min-h-11 max-sm:min-w-11"
                    aria-label="Remove {d.model}"
                    title="Remove from this profile"
                    data-testid="detector-remove"
                    disabled={!editable}
                    onclick={() => onremove?.(i)}
                  />
                </span>
              </div>
            </div>
            <ConfigIssueList issues={rowIssues} showField />
          </li>
        {/each}
      </ol>
    {/if}

    <ConfigIssueList issues={otherIssues} showField />

    {#if editable}
      <div class="flex flex-col gap-2" data-testid="detector-add">
        <div class="flex flex-wrap items-end gap-2">
          <label class="flex min-w-0 flex-col gap-1 text-meta text-fg-2">
            Detector to add
            <select
              class="select max-sm:min-h-11"
              bind:value={chosen}
              disabled={atCap || addable.length === 0}
              data-testid="detector-choice"
            >
              <option value="">Choose a detector</option>
              {#each addable as c (c.id)}
                <option value={c.id}>{c.label}</option>
              {/each}
            </select>
          </label>
          <span
            title={capText ?? (chosen === '' ? 'Choose a detector first' : undefined)}
          >
            <Button
              icon="plus"
              class="max-sm:min-h-11"
              disabled={atCap || chosen === ''}
              data-testid="detector-add-button"
              onclick={add}
            >
              Add detector
            </Button>
          </span>
        </div>
        {#if capText}
          <p class="text-meta text-fg-3" data-testid="detector-cap-help">{capText}</p>
        {/if}
        {#if modelError}
          <p class="text-meta text-danger-text" data-testid="detector-model-error">
            Could not load the detector list: {modelError}
          </p>
        {:else if !atCap && addable.length === 0}
          <p class="text-meta text-fg-3" data-testid="detector-none-left">
            Every detector on this server is already in the list.
          </p>
        {/if}
      </div>
    {/if}

    <p
      class="text-meta text-fg-3"
      role="status"
      aria-live="polite"
      data-testid="detector-save-state"
      data-state={saveState}
    >
      {saveState === 'idle' ? '' : STATUS[saveState]}
    </p>
  {/if}
</section>
