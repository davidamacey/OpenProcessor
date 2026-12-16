<script lang="ts">
  /**
   * `/settings/features`: which optional curation features this project has on (item scores,
   * search by meaning, the vector map, diverse selection), the class-name terms that are flagged
   * instead of offered, and the probe's confidence floor. Every word, option and bound is the
   * server's (`GET .../settings/features`); Save sends only the fields changed with the revision
   * read, and a stale revision asks for a reload.
   */
  import { onMount } from 'svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import SaveBar from '$components/ui/SaveBar.svelte';
  import Section from '$components/ui/Section.svelte';
  import Segmented from '$components/ui/Segmented.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { FeaturesEditor } from '$lib/settings/projectFeaturesEditor.svelte';
  import type { ScoresMode } from '$lib/types_project_features';
  import { keyboardStore } from '$stores/keyboard.svelte';
  import { toastStore } from '$stores/toast.svelte';

  $effect(() => {
    keyboardStore.setScope('settings');
  });

  const editor = new FeaturesEditor();
  const switches = ['semantic_search', 'viz_projection', 'select_diverse'] as const;
  const termFields = ['generic_terms', 'non_object_terms'] as const;

  onMount(() => {
    const ctl = new AbortController();
    void editor.load(ctl.signal);
    return () => {
      ctl.abort();
      editor.dispose();
    };
  });

  async function save(): Promise<void> {
    if (await editor.save()) toastStore.success('Features saved');
  }
</script>

<div class="flex flex-col gap-4">
  <PageHeader
    title="Features"
    description="Which optional curation features this project uses, and the class names it flags instead of offering."
  />

  {#if editor.loading}
    <div data-testid="features-loading" class="flex flex-col gap-3">
      <Skeleton block class="h-24 w-full" />
      <Skeleton block class="h-24 w-full" />
    </div>
  {:else if editor.loadError}
    <ErrorState
      title="Features did not load"
      error={editor.loadError}
      onretry={() => void editor.reload()}
    />
  {:else if editor.answer && editor.draft}
    {@const options = editor.answer.options}
    <div data-testid="features-form" class="flex flex-col gap-4">
      <Section title="Features">
        <div class="flex flex-col gap-4">
          <div data-testid="feature-scores">
            <p class="text-body text-fg-1">{editor.words('scores').label}</p>
            <p class="mb-1 text-meta text-fg-3">{editor.words('scores').help}</p>
            <Segmented
              label={editor.words('scores').label}
              value={editor.draft.scores}
              options={options.scores.map((o) => ({
                value: o.value,
                label: o.label,
              }))}
              onchange={(v) => editor.set('scores', v as ScoresMode)}
            />
          </div>
          {#each switches as field (field)}
            <label
              class="flex items-start gap-2 touch:min-h-11"
              data-testid="feature-{field}"
            >
              <input
                type="checkbox"
                class="mt-0.5"
                data-testid="feature-{field}-input"
                checked={editor.draft[field]}
                onchange={(e) => editor.set(field, e.currentTarget.checked)}
              />
              <span class="min-w-0">
                <span class="block text-body text-fg-1">{editor.words(field).label}</span>
                <span class="block text-meta text-fg-3">{editor.words(field).help}</span>
              </span>
            </label>
          {/each}
        </div>
      </Section>

      <Section
        title="Class names"
        description="One per line, up to {options.max_terms} lines of {options.max_term_length} characters."
      >
        <div class="flex flex-col gap-4">
          {#each termFields as field (field)}
            <label class="block" data-testid="feature-{field}">
              <span class="block text-body text-fg-1">{editor.words(field).label}</span>
              <span class="mb-1 block text-meta text-fg-3">
                {editor.words(field).help}
              </span>
              <textarea
                class="input w-full font-mono"
                rows="5"
                data-testid="feature-{field}-input"
                bind:value={editor.text[field]}></textarea>
            </label>
          {/each}
        </div>
      </Section>

      <Section title="Probe model">
        <label class="block" data-testid="feature-probe_actionable_min_confidence">
          <span class="block text-body text-fg-1">
            {editor.words('probe_actionable_min_confidence').label}
          </span>
          <span class="mb-1 block text-meta text-fg-3">
            {editor.words('probe_actionable_min_confidence').help}
          </span>
          <input
            type="number"
            class="input w-28"
            min={options.probe_actionable_min_confidence.minimum}
            max={options.probe_actionable_min_confidence.maximum}
            step="0.05"
            data-testid="feature-probe_actionable_min_confidence-input"
            value={editor.draft.probe_actionable_min_confidence}
            oninput={(e) => {
              const n = e.currentTarget.valueAsNumber;
              if (!Number.isNaN(n)) editor.set('probe_actionable_min_confidence', n);
            }}
          />
        </label>
      </Section>
    </div>

    {#if editor.conflict}
      <div
        class="space-y-2 rounded border border-warn-line bg-warn-soft p-3 text-body text-warn-text"
        data-testid="features-conflict"
      >
        <p>{editor.saveError}</p>
        <button
          type="button"
          class="btn btn-sm"
          data-testid="features-reload"
          onclick={() => void editor.reload()}
        >
          Reload
        </button>
      </div>
    {:else if editor.saveError}
      <p
        class="text-body text-danger-text"
        role="alert"
        data-testid="features-save-error"
      >
        {editor.saveError}
      </p>
    {/if}

    <SaveBar
      dirty={editor.dirty}
      saving={editor.saving}
      message="You changed this project's features."
      onsave={() => void save()}
      ondiscard={() => editor.discard()}
    />
  {/if}
</div>
