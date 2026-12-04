<script lang="ts">
  import { humanizeId } from '$lib/humanizeId';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import DataTable, { type Column } from '$components/ui/DataTable.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  /**
   * `/settings/open-vocab`: the project's SAM 3 open-vocabulary sets
   * (OpenProcessor v0.4.0). Everything listed is served; `OpenVocabListState`
   * follows it. Absent (one line) until the backend serves the routes.
   */
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import ConfigActivePanel from '$components/config/ConfigActivePanel.svelte';
  import ConfigListDialogs from '$components/config/ConfigListDialogs.svelte';
  import ConfigGate from '$components/config/ConfigGate.svelte';
  import OpenVocabRerunPanel from '$components/openVocab/OpenVocabRerunPanel.svelte';
  import SegmenterNotice from '$components/openVocab/SegmenterNotice.svelte';
  import { formatInstant } from '$lib/format/date';
  import { createCloneDeleteFlow } from '$lib/config/cloneDeleteFlow.svelte';
  import { openVocabAvailability } from '$lib/openVocab/openVocabAvailability.svelte';
  import { OPEN_VOCAB_ACTIVE_COPY } from '$lib/openVocab/openVocabCopy';
  import { createOpenVocabList } from '$lib/openVocab/openVocabListController.svelte';
  import { projectHref } from '$lib/projectPaths';
  import type { OpenVocabSummary } from '$lib/types_openVocab';
  import { keyboardStore } from '$stores/keyboard.svelte';
  import { toastStore } from '$stores/toast.svelte';

  $effect(() => {
    keyboardStore.setScope('settings');
  });

  const list = createOpenVocabList();

  $effect(() => {
    if (openVocabAvailability.available !== true) return;
    list.start();
    return () => list.stop();
  });

  let creating = $state(false);
  let newName = $state('');

  const editorPath = (name: string) =>
    projectHref(`/settings/open-vocab/${encodeURIComponent(name)}`);

  const columns: Column<OpenVocabSummary>[] = [
    { id: 'name', label: 'Name', value: (s) => s.display_name },
    { id: 'revision', label: 'Revision', numeric: true, value: (s) => s.revision ?? 0 },
    { id: 'targets', label: 'Targets', numeric: true, value: (s) => s.n_enabled_targets },
    { id: 'ingest', label: 'Runs on ingest', value: (s) => String(s.run_on_ingest) },
    { id: 'updated', label: 'Updated', value: (s) => s.updated_at ?? '' },
    { id: 'actions', label: 'Actions', acts: true },
  ];

  const flow = createCloneDeleteFlow<OpenVocabSummary>(list, editorPath);

  async function doCreate(): Promise<void> {
    const doc = await list.create(newName);
    if (!doc) return;
    creating = false;
    newName = '';
    toastStore.success(`Created ${doc.name}`);
    await goto(resolve(editorPath(doc.name)));
  }
</script>

<div class="flex flex-col gap-4">
  <PageHeader
    title="Open-vocabulary sets"
    back={{ label: 'Settings', href: projectHref('/settings') }}
  />
  <p class="text-body text-fg-2">
    An open-vocabulary set lists things to find by describing them in words: each target
    has a prompt, and optionally the class its hits are stored as. One set is active per
    project. Open a set to edit and test it.
  </p>

  <ConfigGate
    store={openVocabAvailability}
    what="open-vocabulary sets"
    unavailableText="Open-vocabulary sets are not available on this backend."
    testid="open-vocab-unavailable"
  >
    <SegmenterNotice segmenter={list.list?.segmenter ?? null} />

    <ConfigActivePanel
      ctl={list.active}
      copy={OPEN_VOCAB_ACTIVE_COPY}
      onrollback={() => list.rollback()}
      ondeactivate={() => list.deactivate()}
    />

    {#if list.loadError && !list.list}
      <p class="text-body text-danger-text" data-testid="open-vocab-load-error">
        {list.loadError}
      </p>
    {:else if !list.list}
      <p class="text-body text-fg-3">Loading…</p>
    {:else}
      {@const l = list.list}
      <section
        class="surface min-w-0 p-4"
        aria-label="Sets"
        data-testid="open-vocab-table"
      >
        <div class="mb-2 flex items-center gap-3">
          <h2 class="text-title font-semibold">Sets</h2>
          <span class="grow"></span>
          <button
            type="button"
            class="btn btn-sm btn-primary"
            data-testid="open-vocab-new"
            onclick={() => {
              list.createError = null;
              creating = true;
            }}
          >
            New set
          </button>
        </div>
        {#if l.sets.length === 0}
          <div data-testid="open-vocab-empty">
            <EmptyState
              title="No sets yet"
              description="Create one, or clone a template below."
            />
          </div>
        {:else}
          <DataTable
            {columns}
            rows={l.sets}
            rowKey={(s) => s.name}
            rowTestId={() => 'open-vocab-row'}
            label="Open-vocabulary sets"
            maxHeightClass="max-h-none"
          >
            {#snippet cell(s, col)}
              {#if col.id === 'name'}
                <a
                  class="inline-flex min-h-6 touch:min-h-11 items-center text-accent-text hover:underline"
                  href={resolve(editorPath(s.name))}
                >
                  {s.display_name}
                </a>
                {#if s.active}
                  <span
                    class="ml-1 rounded border border-success/40 bg-success/10 px-1.5 text-caption text-success-text"
                    data-testid="open-vocab-active-chip"
                  >
                    active{s.active_revision != null ? ` r${s.active_revision}` : ''}
                  </span>
                  {#if s.revision != null && s.active_revision != null && s.revision !== s.active_revision}
                    <span class="ml-1 block text-caption text-warn-text">
                      saved r{s.revision}, active r{s.active_revision}
                    </span>
                  {/if}
                {/if}
              {:else if col.id === 'revision'}
                <span class="text-meta">
                  {s.revision ?? '—'}{s.read_only ? ' · read-only' : ''}
                </span>
              {:else if col.id === 'targets'}
                <span class="text-meta">{s.n_enabled_targets} of {s.n_targets} on</span>
              {:else if col.id === 'ingest'}
                <span class="text-meta">{s.run_on_ingest ? 'Yes' : 'No'}</span>
              {:else if col.id === 'updated'}
                <span class="text-meta text-fg-3">
                  {s.updated_at ? formatInstant(s.updated_at) : '—'}
                </span>
              {:else if col.id === 'actions'}
                <div class="flex flex-nowrap justify-end gap-1">
                  <a
                    class="btn btn-sm"
                    aria-label="Open {s.display_name}"
                    href={resolve(editorPath(s.name))}
                  >
                    Open
                  </a>
                  <button
                    type="button"
                    class="btn btn-sm"
                    aria-label="Clone {s.display_name}"
                    onclick={() => flow.openClone({ name: s.name, source: null })}
                  >
                    Clone
                  </button>
                  {#if !s.read_only}
                    <button
                      type="button"
                      class="btn btn-sm"
                      aria-label="Delete {s.display_name}"
                      onclick={() => flow.askDelete(s)}
                    >
                      Delete
                    </button>
                  {/if}
                </div>
              {/if}
            {/snippet}
          </DataTable>
        {/if}
      </section>

      {#if l.templates.length > 0}
        <section class="surface flex flex-col gap-2 p-4" aria-label="Templates">
          <h2 class="text-title font-semibold">Templates</h2>
          <p class="text-meta text-fg-2">
            Starting points. Clone one to get a set you can edit and activate.
          </p>
          <ul class="space-y-1 text-body" data-testid="open-vocab-templates">
            {#each l.templates as t (t.name + t.path)}
              <li class="flex flex-wrap items-center gap-2" data-testid="template-row">
                <span class="font-medium text-fg-1" title={t.name}>
                  {t.display_name ?? humanizeId(t.name)}
                </span>
                <span class="text-meta text-fg-3">{t.n_targets} targets</span>
                <button
                  type="button"
                  class="btn btn-sm"
                  aria-label="Clone the template {t.display_name ?? humanizeId(t.name)}"
                  onclick={() => flow.openClone({ name: t.name, source: 'template' })}
                >
                  Clone
                </button>
              </li>
            {/each}
          </ul>
        </section>
      {/if}

      <OpenVocabRerunPanel
        active={list.active.active?.active.name != null}
        vocabulary={list.vocabulary}
      />
    {/if}
  </ConfigGate>
</div>

{#if creating}
  <ConfirmDialog
    title="New open-vocabulary set"
    confirmLabel="Create"
    busy={list.busy}
    confirmDisabled={newName.trim() === ''}
    onconfirm={() => void doCreate()}
    oncancel={() => (creating = false)}
  >
    <label class="flex flex-col gap-1 text-meta text-fg-2">
      Set name
      <input
        class="input input-sm font-mono"
        bind:value={newName}
        data-testid="open-vocab-new-name"
      />
    </label>
    <p class="text-meta text-fg-3">
      The set starts with the server's defaults; add targets in the editor.
    </p>
    {#if list.createError}<p
        class="text-danger-text"
        data-testid="open-vocab-create-error"
      >
        {list.createError}
      </p>{/if}
  </ConfirmDialog>
{/if}

<ConfigListDialogs {flow} {list} nameLabel="New set name">
  {#snippet deleteNote(row)}
    Deletes the set at revision {row.revision}. Items it already found keep their results.
  {/snippet}
</ConfigListDialogs>
