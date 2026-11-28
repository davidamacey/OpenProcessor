<script lang="ts">
  import { humanizeId } from '$lib/humanizeId';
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
  import ConfigRowTail from '$components/config/ConfigRowTail.svelte';
  import ConfigListDialogs from '$components/config/ConfigListDialogs.svelte';
  import ConfigGate from '$components/config/ConfigGate.svelte';
  import OpenVocabRerunPanel from '$components/openVocab/OpenVocabRerunPanel.svelte';
  import SegmenterNotice from '$components/openVocab/SegmenterNotice.svelte';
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
  <PageHeader title="Open-vocabulary sets">
    {#snippet actions()}
      <a class="link-meta" href={resolve(projectHref('/settings'))}>Back to settings</a>
    {/snippet}
  </PageHeader>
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
      <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
      <section
        class="surface relative min-w-0 overflow-x-auto scroll-cue-x p-4"
        tabindex="0"
        aria-label="Sets"
      >
        <div class="mb-2 flex items-center gap-3">
          <h2 class="text-title font-semibold">Sets</h2>
          <span class="grow"></span>
          <button
            type="button"
            class="btn btn-sm"
            data-testid="open-vocab-new"
            onclick={() => {
              list.createError = null;
              creating = true;
            }}>New set</button
          >
        </div>
        <table class="w-full text-left text-body" data-testid="open-vocab-table">
          <thead class="text-meta text-fg-3">
            <tr>
              <th class="py-1 pr-3 font-normal">Name</th>
              <th class="py-1 pr-3 font-normal">Display name</th>
              <th class="py-1 pr-3 font-normal">Revision</th>
              <th class="py-1 pr-3 font-normal">Targets</th>
              <th class="py-1 pr-3 font-normal">Runs on ingest</th>
              <th class="py-1 pr-3 font-normal">Updated</th>
              <th class="py-1 font-normal"><span class="sr-only">Actions</span></th>
            </tr>
          </thead>
          <tbody>
            {#each l.sets as s (s.name)}
              <tr
                class="border-t border-line align-top"
                data-testid="open-vocab-row"
                data-name={s.name}
              >
                <td class="py-1.5 pr-3">
                  <a
                    class="text-accent-text hover:underline"
                    href={resolve(editorPath(s.name))}><code>{s.name}</code></a
                  >
                  {#if s.active}
                    <span
                      class="ml-1 rounded border border-success/40 bg-success/10 px-1.5 text-caption text-success-text"
                      data-testid="open-vocab-active-chip"
                      >active{s.active_revision != null
                        ? ` r${s.active_revision}`
                        : ''}</span
                    >
                    {#if s.revision != null && s.active_revision != null && s.revision !== s.active_revision}
                      <span class="ml-1 block text-caption text-warn-text"
                        >saved r{s.revision}, active r{s.active_revision}</span
                      >
                    {/if}
                  {/if}
                </td>
                <td class="py-1.5 pr-3 text-meta text-fg-1">{s.display_name || '—'}</td>
                <td class="py-1.5 pr-3 text-meta tabular-nums">
                  {s.revision ?? '—'}{s.read_only ? ' · read-only' : ''}
                </td>
                <td class="py-1.5 pr-3 text-meta">
                  {s.n_enabled_targets} enabled of {s.n_targets}
                </td>
                <td class="py-1.5 pr-3 text-meta">{s.run_on_ingest ? 'yes' : 'no'}</td>
                <ConfigRowTail row={s} {flow}>
                  {#snippet lead()}
                    <a class="btn btn-sm" href={resolve(editorPath(s.name))}>Open</a>
                  {/snippet}
                </ConfigRowTail>
              </tr>
            {/each}
          </tbody>
        </table>
        {#if l.sets.length === 0}
          <p class="mt-2 text-body text-fg-2" data-testid="open-vocab-empty">
            No sets yet. Create one, or clone a template below.
          </p>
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
                <span class="font-medium text-fg-1" title={t.name}
                  >{t.display_name ?? humanizeId(t.name)}</span
                >
                <span class="text-meta text-fg-3">{t.n_targets} targets</span>
                <button
                  type="button"
                  class="btn btn-sm"
                  onclick={() => flow.openClone({ name: t.name, source: 'template' })}
                  >Clone</button
                >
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
