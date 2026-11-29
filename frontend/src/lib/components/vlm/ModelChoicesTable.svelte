<script lang="ts">
  /**
   * Every model choice the installation exposes, read only
   * (`GET /config/vocabulary` `model_choices`): the label, where it is set (the served scope
   * label), its current value by name, the vector size, the options, and whether a person can
   * change it (with the served `settable_via` / `reason` as help). A role that has an editor
   * links to it (`modelChoiceLinks.ts`).
   */
  import { resolve } from '$app/paths';
  import DataTable, { type Column } from '$components/ui/DataTable.svelte';
  import { modelChoiceLink } from '$lib/vlm/modelChoiceLinks';
  import { projectHref } from '$lib/projectPaths';
  import type { ModelChoice } from '$lib/types_profiles';

  interface Props {
    choices: ModelChoice[];
    /** The served `labels.scope`. */
    scopeLabels: Record<string, string>;
  }

  let { choices, scopeLabels }: Props = $props();

  const columns: Column<ModelChoice>[] = [
    { id: 'choice', label: 'Choice', value: (c) => c.label },
    {
      id: 'set',
      label: 'Where it is set',
      value: (c) => scopeLabels[c.scope] ?? c.scope,
    },
    {
      id: 'current',
      label: 'Current',
      value: (c) => c.current_label ?? c.current ?? '',
      full: (c) => c.current_label ?? c.current ?? '',
    },
    { id: 'dims', label: 'Vector size', numeric: true, value: (c) => c.dims ?? 0 },
    { id: 'options', label: 'Options' },
    { id: 'change', label: 'Changing it' },
  ];
</script>

{#if choices.length === 0}
  <p class="text-body text-fg-3" data-testid="model-choices-empty">
    No model choices served.
  </p>
{:else}
  <div data-testid="model-choices">
    <DataTable
      {columns}
      rows={choices}
      rowKey={(c) => c.role}
      label="Model choices"
      stack
      stackUntil="7xl"
      maxHeightClass="max-h-none"
    >
      {#snippet cell(c, col)}
        {#if col.id === 'choice'}
          {@const link = modelChoiceLink(c.role)}
          <span data-testid="model-choice-row" data-role={c.role}>
            {#if link}
              <a
                class="inline-flex min-h-6 touch:min-h-11 items-center text-accent-text hover:underline"
                href={resolve(projectHref(link))}
              >
                {c.label}
              </a>
            {:else}
              <span class="text-fg-1">{c.label}</span>
            {/if}
          </span>
        {:else if col.id === 'set'}
          <span class="text-meta">{scopeLabels[c.scope] ?? c.scope}</span>
        {:else if col.id === 'current'}
          <span class="text-meta">{c.current_label ?? c.current ?? '—'}</span>
        {:else if col.id === 'dims'}
          <span class="text-meta">{c.dims ?? '—'}</span>
        {:else if col.id === 'options'}
          <span class="block @7xl:min-w-40 whitespace-normal text-meta">
            {#each c.choices as ch (ch.id)}
              <span class="mr-1 inline-block">{ch.label}</span>
            {:else}
              <span class="text-fg-3">—</span>
            {/each}
          </span>
        {:else if col.id === 'change'}
          <span class="block @7xl:min-w-72 whitespace-normal text-meta text-fg-2">
            {c.settable ? 'You can change it.' : 'Fixed for this installation.'}
            {#if c.settable_via}<span class="block">{c.settable_via}</span>{/if}
            {#if c.reason}<span class="block">{c.reason}</span>{/if}
          </span>
        {/if}
      {/snippet}
    </DataTable>
  </div>
{/if}
