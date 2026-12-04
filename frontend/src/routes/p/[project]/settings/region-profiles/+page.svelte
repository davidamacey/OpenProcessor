<script lang="ts">
  import EmptyState from '$components/ui/EmptyState.svelte';
  import DataTable, { type Column } from '$components/ui/DataTable.svelte';
  import Disclosure from '$components/ui/Disclosure.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  /**
   * `/settings/region-profiles` — the project's region profiles
   * Everything listed is served; `ProfileList` follows it. Absent (one line)
   * until the backend serves region profiles.
   */
  import { resolve } from '$app/paths';
  import { humanizeId } from '$lib/humanizeId';
  import ConfigActivePanel from '$components/config/ConfigActivePanel.svelte';
  import ConfigGate from '$components/config/ConfigGate.svelte';
  import ConfigListDialogs from '$components/config/ConfigListDialogs.svelte';
  import ProfileImpactPanel from '$components/profiles/ProfileImpactPanel.svelte';
  import ProfileVocabularyPanel from '$components/profiles/ProfileVocabularyPanel.svelte';
  import { formatInstant } from '$lib/format/date';
  import { createCloneDeleteFlow } from '$lib/config/cloneDeleteFlow.svelte';
  import { PROFILE_ACTIVE_COPY } from '$lib/profiles/profileCopy';
  import { createProfileList } from '$lib/profiles/profileListController.svelte';
  import { profilesAvailability } from '$lib/profiles/profilesAvailability.svelte';
  import { projectHref } from '$lib/projectPaths';
  import type { RegionProfileSummary } from '$lib/types_profiles';
  import { keyboardStore } from '$stores/keyboard.svelte';

  $effect(() => {
    keyboardStore.setScope('settings');
  });

  const list = createProfileList();

  $effect(() => {
    if (profilesAvailability.available !== true) return;
    list.start();
    return () => list.stop();
  });

  const columns: Column<RegionProfileSummary>[] = [
    { id: 'name', label: 'Name', value: (p) => p.profile_display_name },
    { id: 'region', label: 'Region', value: (p) => p.display_name ?? '' },
    { id: 'source', label: 'Source', value: (p) => p.source },
    { id: 'revision', label: 'Revision', numeric: true, value: (p) => p.revision ?? 0 },
    { id: 'finds', label: 'Finds regions with' },
    { id: 'classes', label: 'Item classes' },
    { id: 'updated', label: 'Updated', value: (p) => p.updated_at ?? '' },
    { id: 'actions', label: 'Actions', acts: true },
  ];

  const flow = createCloneDeleteFlow<RegionProfileSummary>(list, (name) =>
    projectHref(`/settings/region-profiles/${encodeURIComponent(name)}`),
  );
</script>

<div class="flex flex-col gap-4">
  <PageHeader
    title="Region profiles"
    back={{ label: 'Settings', href: projectHref('/settings') }}
  />
  <p class="text-body text-fg-2">
    A region profile says which part of an item to find (and whether to read text on it):
    which item classes to search, the detector and segmenter that propose boxes, and how
    many to keep. Open a profile to edit it and make it the active one.
  </p>

  <ConfigGate
    store={profilesAvailability}
    what="region profiles"
    unavailableText="Region-profile editing is not available on this backend."
    testid="profiles-unavailable"
  >
    <ConfigActivePanel
      ctl={list.active}
      copy={PROFILE_ACTIVE_COPY}
      onrollback={() => list.rollback()}
      ondeactivate={() => list.deactivate()}
    >
      {#snippet actions()}
        <button
          type="button"
          class="btn btn-sm"
          disabled={list.impactLoading}
          data-testid="impact-open"
          title="How many items each profile revision made, and which items a profile change never touches."
          onclick={() => void list.loadImpact()}
        >
          {list.impact ? 'Refresh impact' : 'Show impact'}
        </button>
      {/snippet}
    </ConfigActivePanel>

    {#if list.impactError}
      <p class="text-body text-danger-text" data-testid="impact-error">
        {list.impactError}
      </p>
    {/if}
    {#if list.impact}
      <ProfileImpactPanel impact={list.impact} />
    {/if}

    {#if list.loadError && !list.list}
      <p class="text-body text-danger-text" data-testid="profiles-load-error">
        {list.loadError}
      </p>
    {:else if !list.list}
      <p class="text-body text-fg-3">Loading…</p>
    {:else}
      {@const l = list.list}
      <section
        class="surface min-w-0 p-4"
        aria-label="Profiles"
        data-testid="profiles-table"
      >
        <h2 class="mb-2 text-title font-semibold">Profiles</h2>
        {#if l.profiles.length === 0}
          <div data-testid="profiles-empty">
            <EmptyState
              title="No profiles yet"
              description="Clone a template below to start one."
            />
          </div>
        {:else}
          <DataTable
            {columns}
            rows={l.profiles}
            rowKey={(p) => p.name}
            rowTestId={() => 'profile-row'}
            label="Region profiles"
            maxHeightClass="max-h-none"
          >
            {#snippet cell(p, col)}
              {#if col.id === 'name'}
                <a
                  class="inline-flex min-h-6 touch:min-h-11 items-center text-accent-text hover:underline"
                  href={resolve(
                    projectHref(
                      `/settings/region-profiles/${encodeURIComponent(p.name)}`,
                    ),
                  )}
                >
                  {p.profile_display_name}
                </a>
                {#if p.active}
                  <span
                    class="ml-1 rounded border border-success/40 bg-success/10 px-1.5 text-caption text-success-text"
                    data-testid="profile-active-chip"
                  >
                    active{p.active_revision != null ? ` r${p.active_revision}` : ''}
                  </span>
                  {#if p.revision != null && p.active_revision != null && p.revision !== p.active_revision}
                    <span
                      class="ml-1 block text-caption text-warn-text"
                      data-testid="profile-saved-vs-active"
                    >
                      saved r{p.revision}, active r{p.active_revision}
                    </span>
                  {/if}
                {/if}
              {:else if col.id === 'region'}
                <span class="text-meta">
                  <span class="text-fg-1">{p.display_name ?? '—'}</span>
                  <span class="block text-fg-3">
                    {p.reads_text ? 'Reads text' : 'No text'}
                  </span>
                </span>
              {:else if col.id === 'source'}
                <span class="text-meta text-fg-2">
                  {p.source}{p.read_only ? ' · read-only' : ''}
                </span>
              {:else if col.id === 'revision'}
                <span class="text-meta">{p.revision ?? '—'}</span>
              {:else if col.id === 'finds'}
                <span class="block min-w-56 whitespace-normal text-meta">
                  <span class="block">Detector: {p.detector_display_name || 'none'}</span>
                  <span class="block">
                    Segmenter prompt: {p.segmenter_text_prompt || 'none'}
                  </span>
                  {#if p.max_regions_per_item != null}
                    <span class="block text-fg-3">
                      Up to {p.max_regions_per_item} per item
                    </span>
                  {/if}
                </span>
              {:else if col.id === 'classes'}
                <span class="text-meta text-fg-2">
                  {p.parent_classes.length > 0 ? p.parent_classes.join(', ') : '—'}
                </span>
              {:else if col.id === 'updated'}
                <span class="text-meta text-fg-3">
                  {p.updated_at ? formatInstant(p.updated_at) : '—'}
                </span>
              {:else if col.id === 'actions'}
                <div class="flex flex-nowrap justify-end gap-1">
                  <button
                    type="button"
                    class="btn btn-sm"
                    aria-label="Clone {p.profile_display_name}"
                    onclick={() => flow.openClone({ name: p.name, source: null })}
                  >
                    Clone
                  </button>
                  {#if !p.read_only}
                    <button
                      type="button"
                      class="btn btn-sm"
                      aria-label="Delete {p.profile_display_name}"
                      onclick={() => flow.askDelete(p)}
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

      {#if (l.templates ?? []).length > 0}
        <section class="surface flex flex-col gap-2 p-4" aria-label="Templates">
          <h2 class="text-title font-semibold">Templates</h2>
          <p class="text-meta text-fg-2">
            Starting points. Clone one to get a profile you can edit and activate.
          </p>
          <ul class="space-y-1 text-body" data-testid="profile-templates">
            {#each l.templates ?? [] as t (t.name + t.path)}
              <li class="flex flex-wrap items-center gap-2" data-testid="template-row">
                <span class="font-medium text-fg-1" title={t.name}>
                  {t.display_name ?? humanizeId(t.name)}
                </span>
                <span class="text-meta text-fg-3">
                  {t.reads_text ? 'reads text' : 'no text'}
                </span>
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

      <Disclosure
        data-testid="vocabulary-details"
        ontoggle={(e) => {
          if ((e.currentTarget as HTMLDetailsElement).open) void list.loadVocabulary();
        }}
        class="surface p-4"
        summaryClass="text-title font-semibold"
      >
        {#snippet summary()}Models and sources{/snippet}
        <p class="mt-1 text-meta text-fg-2">
          What this deployment serves for a profile to use. Read only; a profile picks
          from these.
        </p>
        <div class="mt-3">
          {#if list.vocabularyError}
            <p class="text-body text-danger-text">{list.vocabularyError}</p>
          {:else if list.vocabulary}
            <ProfileVocabularyPanel vocab={list.vocabulary} />
          {:else}
            <p class="text-body text-fg-3">Loading…</p>
          {/if}
        </div>
      </Disclosure>
    {/if}
  </ConfigGate>
</div>

<ConfigListDialogs {flow} {list} nameLabel="New profile name">
  {#snippet deleteNote(row)}
    Deletes the profile at revision {row.revision}. Items it already produced keep their
    results.
  {/snippet}
</ConfigListDialogs>
