<script lang="ts">
  import DataTable, { type Column } from '$components/ui/DataTable.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  /**
   * `/settings/prompt-packs` — the project's VLM prompt packs.
   * Everything listed is served; `PackList` follows it. Absent (one line)
   * until the backend serves prompt packs.
   */
  import { resolve } from '$app/paths';
  import PackActivePanel from '$components/packs/PackActivePanel.svelte';
  import ConfigListDialogs from '$components/config/ConfigListDialogs.svelte';
  import ConfigGate from '$components/config/ConfigGate.svelte';
  import { packsAvailability } from '$lib/packs/packsAvailability.svelte';
  import { createCloneDeleteFlow } from '$lib/config/cloneDeleteFlow.svelte';
  import { formatInstant } from '$lib/format/date';
  import { createPackList } from '$lib/packs/packListController.svelte';
  import { projectHref } from '$lib/projectPaths';
  import type { PromptPackSummary } from '$lib/types_packs';
  import { keyboardStore } from '$stores/keyboard.svelte';

  $effect(() => {
    keyboardStore.setScope('settings');
  });

  const list = createPackList();

  $effect(() => {
    if (packsAvailability.available !== true) return;
    list.start();
    return () => list.stop();
  });

  const columns: Column<PromptPackSummary>[] = [
    { id: 'name', label: 'Name', value: (p) => p.display_name },
    { id: 'source', label: 'Source', value: (p) => p.source },
    { id: 'revision', label: 'Revision', numeric: true, value: (p) => p.revision ?? 0 },
    { id: 'description', label: 'Description' },
    { id: 'updated', label: 'Updated', value: (p) => p.updated_at ?? '' },
    { id: 'actions', label: 'Actions', acts: true },
  ];

  const flow = createCloneDeleteFlow<PromptPackSummary>(list, (name) =>
    projectHref(`/settings/prompt-packs/${encodeURIComponent(name)}`),
  );
</script>

<div class="flex flex-col gap-4">
  <PageHeader title="Prompt packs">
    {#snippet actions()}
      <a class="link-meta" href={resolve(projectHref('/settings'))}>Back to settings</a>
    {/snippet}
  </PageHeader>
  <p class="text-body text-fg-2">
    A prompt pack holds the instructions the VLM gets for classifying items and checking
    regions. Open a pack to edit it, test it on a crop and make it the active one.
  </p>

  <ConfigGate
    store={packsAvailability}
    what="prompt packs"
    unavailableText="Prompt-pack editing is not available on this backend."
    testid="packs-unavailable"
  >
    <PackActivePanel ctl={list.active} onrollback={() => list.rollback()} />

    {#if list.loadError && !list.list}
      <p class="text-body text-danger-text" data-testid="packs-load-error">
        {list.loadError}
      </p>
    {:else if !list.list}
      <p class="text-body text-fg-3">Loading…</p>
    {:else}
      {@const l = list.list}
      <section class="surface min-w-0 p-4" aria-label="Packs" data-testid="packs-table">
        <h2 class="mb-2 text-title font-semibold">Packs</h2>
        <DataTable
          {columns}
          rows={l.packs}
          rowKey={(p) => p.name}
          rowTestId={() => 'pack-row'}
          label="Prompt packs"
          maxHeightClass="max-h-none"
        >
          {#snippet cell(p, col)}
            {#if col.id === 'name'}
              <a
                class="inline-flex min-h-6 items-center text-accent-text hover:underline"
                href={resolve(
                  projectHref(`/settings/prompt-packs/${encodeURIComponent(p.name)}`),
                )}
              >
                {p.display_name}
              </a>
              {#if p.active}
                <span
                  class="ml-1 rounded border border-success/40 bg-success/10 px-1.5 text-caption text-success-text"
                  data-testid="pack-active-chip"
                >
                  active{p.active_revision != null ? ` r${p.active_revision}` : ''}
                </span>
              {/if}
              {#if p.asks_region_text}
                <span class="ml-1 text-caption text-fg-3">Asks for region text</span>
              {/if}
            {:else if col.id === 'source'}
              <span class="text-meta text-fg-2">
                {p.source}{p.read_only ? ' · read-only' : ''}
              </span>
            {:else if col.id === 'revision'}
              <span class="text-meta">{p.revision ?? '—'}</span>
            {:else if col.id === 'description'}
              <span class="text-meta text-fg-2">{p.description ?? ''}</span>
            {:else if col.id === 'updated'}
              <span class="text-meta text-fg-3">
                {p.updated_at ? formatInstant(p.updated_at) : '—'}
              </span>
            {:else if col.id === 'actions'}
              <div class="flex flex-nowrap justify-end gap-1">
                <button
                  type="button"
                  class="btn btn-sm"
                  aria-label="Clone {p.display_name}"
                  onclick={() => flow.openClone({ name: p.name, source: null })}
                >
                  Clone
                </button>
                {#if !p.read_only}
                  <button
                    type="button"
                    class="btn btn-sm"
                    aria-label="Delete {p.display_name}"
                    onclick={() => flow.askDelete(p)}
                  >
                    Delete
                  </button>
                {/if}
              </div>
            {/if}
          {/snippet}
        </DataTable>
      </section>

      {#if l.templates.length > 0}
        <section class="surface flex flex-col gap-2 p-4" aria-label="Templates">
          <h2 class="text-title font-semibold">Templates</h2>
          <p class="text-meta text-fg-2">
            Starting points. Clone one to get a pack you can edit.
          </p>
          <ul class="space-y-1 text-body" data-testid="templates">
            {#each l.templates as t, i (t.name + t.path)}
              <li class="flex flex-wrap items-center gap-2" data-testid="template-row">
                <span class="font-medium text-fg-1">{t.display_name ?? t.name}</span>
                <button
                  type="button"
                  class="btn btn-sm {i === 0 ? 'btn-primary' : ''}"
                  aria-label="Clone the template {t.display_name ?? t.name}"
                  onclick={() => flow.openClone({ name: t.name, source: 'template' })}
                >
                  Clone
                </button>
              </li>
            {/each}
          </ul>
        </section>
      {/if}
    {/if}
  </ConfigGate>
</div>

<ConfigListDialogs {flow} {list} nameLabel="New pack name">
  {#snippet deleteNote(row)}
    Deletes the pack at revision {row.revision}. Its revision history is kept.
  {/snippet}
</ConfigListDialogs>
