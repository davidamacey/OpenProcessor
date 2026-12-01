<script lang="ts" module>
  import type { ActivePanelCopy } from '$components/config/ConfigActivePanel.svelte';

  const ACTIVE_COPY: ActivePanelCopy = {
    title: 'Active ingest profile',
    noneText: 'Ingest uses the detectors of the deployment settings',
    appliedColumn: 'Profile',
    appliedRef: 'profile',
    appliedNoneText: 'none',
    rollbackTitle: 'Roll back the active ingest profile',
    rollbackBlurb:
      'Photos you ingest next use the profile you roll back to. Photos already in the project keep their objects.',
  };
</script>

<script lang="ts">
  /**
   * `/settings/ingest-profiles/[name]`: one ingest profile's editor. The person chooses the
   * detectors an ingest runs: add, remove, reorder, and read what the list costs. The schema
   * rows, the model list, the cap, the cost sentences and every validation issue are served;
   * `IngestProfileEditor` holds the draft and follows the server.
   */
  import { page } from '$app/state';
  import ConfigActivateDialog from '$components/config/ConfigActivateDialog.svelte';
  import ConfigActivePanel from '$components/config/ConfigActivePanel.svelte';
  import ConfigDescriptionField from '$components/config/ConfigDescriptionField.svelte';
  import ConfigDocHeader from '$components/config/ConfigDocHeader.svelte';
  import ConfigRestoreDialog from '$components/config/ConfigRestoreDialog.svelte';
  import ConfigRevisions from '$components/config/ConfigRevisions.svelte';
  import ConfigSavePanel from '$components/config/ConfigSavePanel.svelte';
  import ConfigViewingBanner from '$components/config/ConfigViewingBanner.svelte';
  import ConfigIssueList from '$components/config/ConfigIssueList.svelte';
  import IngestDetectorList from '$components/detector/IngestDetectorList.svelte';
  import { createIngestProfileEditor } from '$lib/ingest/ingestProfileEditorController.svelte';
  import type { ConfigDocBase } from '$lib/types_config';
  import { keyboardStore } from '$stores/keyboard.svelte';
  import { toastStore } from '$stores/toast.svelte';

  $effect(() => {
    keyboardStore.setScope('settings');
  });

  const profileName = $derived(page.params.name ?? '');
  const ed = $derived(createIngestProfileEditor(profileName));

  $effect(() => {
    const e = ed;
    e.start();
    return () => e.stop();
  });

  let activating = $state<ConfigDocBase<unknown> | null>(null);
  let restoring = $state(false);
  let saved = $state(false);

  $effect(() => {
    if (ed.dirty) saved = false;
  });

  const view = $derived(
    ed.loadError && !ed.doc ? 'error' : !ed.doc || !ed.schema ? 'loading' : 'ready',
  );
  const saveState = $derived(
    ed.saving ? 'saving' : ed.dirty ? 'unsaved' : saved ? 'saved' : 'idle',
  );
  const shownReport = $derived(ed.viewing ? ed.viewing.validation : ed.report);
  const lastActivation = $derived(ed.active.lastActivation);

  async function doSave(): Promise<void> {
    if (!(await ed.save())) return;
    saved = true;
    const n = ed.detectors.length;
    toastStore.success(
      `Saved revision ${ed.doc?.revision} with ${n} detector${n === 1 ? '' : 's'}`,
    );
  }

  function openActivate(target: ConfigDocBase<unknown>): void {
    ed.active.clearAction();
    activating = target;
  }
</script>

<div class="@container flex flex-col gap-4">
  <ConfigDocHeader
    name={profileName}
    doc={ed.doc}
    listPath="/settings/ingest-policy"
    listLabel="Ingest policy"
    lineage
  />

  {#if view !== 'ready'}
    <section class="surface p-4">
      <IngestDetectorList {view} error={ed.loadError} onretry={() => void ed.load()} />
    </section>
  {:else if ed.doc}
    {@const d = ed.doc}
    <ConfigActivePanel
      ctl={ed.active}
      copy={ACTIVE_COPY}
      onrollback={() => ed.active.rollback()}
    />

    {#if lastActivation}
      <section
        class="surface flex flex-col gap-2 p-4 text-body"
        aria-label="Activation result"
        data-testid="activation-result"
      >
        <h2 class="text-body font-semibold">
          Activated {lastActivation.active.name}{lastActivation.active.revision != null
            ? ` r${lastActivation.active.revision}`
            : ''}
        </h2>
        <p class="text-meta text-fg-2">
          Photos you ingest from now on run this profile's detectors. Photos already in
          the project keep their objects.
        </p>
        {#if lastActivation.main_change_sentence}
          <p class="text-meta text-warn-text" data-testid="activation-main-change">
            {lastActivation.main_change_sentence}
          </p>
        {/if}
        <ConfigIssueList
          issues={[
            ...(lastActivation.validation?.errors ?? []),
            ...(lastActivation.validation?.warnings ?? []),
          ]}
          showField
        />
      </section>
    {/if}

    <div class="grid gap-4 @4xl:grid-cols-[minmax(0,1fr)_20rem]">
      <section
        class="surface flex min-w-0 flex-col gap-4 p-4"
        aria-label="Profile detectors"
      >
        <ConfigViewingBanner
          {ed}
          onrestore={() => (restoring = true)}
          onactivate={() => ed.viewing && openActivate(ed.viewing)}
        />
        {#if d.read_only}
          <p class="text-body text-fg-2" data-testid="profile-read-only">
            This profile is read-only. Create a new profile to make your own list.
          </p>
        {/if}
        <ConfigDescriptionField {ed} />
        <IngestDetectorList
          {view}
          detectors={ed.detectors}
          mainOutputRow={ed.row('main', 'output')}
          laterOutputRow={ed.row('later', 'output')}
          maxDetectors={ed.schema?.max_detectors ?? null}
          modelChoices={ed.modelChoices}
          modelError={ed.vocabularyError}
          cost={ed.cost}
          issues={[...(shownReport?.errors ?? []), ...(shownReport?.warnings ?? [])]}
          editable={ed.editable}
          {saveState}
          onadd={(m) => ed.addDetector(m)}
          onremove={(i) => ed.removeDetector(i)}
          onmove={(i, to) => ed.moveDetector(i, to)}
          onoutput={(i, o) => ed.setOutput(i, o)}
        />
      </section>

      <aside
        class="order-first flex min-w-0 flex-col gap-4 @4xl:sticky @4xl:top-4 @4xl:order-none @4xl:self-start"
      >
        <ConfigSavePanel
          {ed}
          report={shownReport}
          noun="profile"
          onsave={() => void doSave()}
          onactivate={() => openActivate(d)}
        />
        <ConfigRevisions {ed} />
      </aside>
    </div>
  {/if}
</div>

{#if activating}
  <ConfigActivateDialog
    {ed}
    target={activating}
    blurb="Photos you ingest after this run the detectors of this profile. Photos already in the project keep their objects."
    onclose={() => (activating = null)}
    onactivated={(t) =>
      toastStore.success(
        `Activated ${t.name}${t.revision == null ? '' : ` r${t.revision}`}`,
      )}
  />
{/if}

{#if restoring}
  <ConfigRestoreDialog
    {ed}
    noun="profile"
    onclose={() => (restoring = false)}
    onrestored={(from, to) =>
      toastStore.success(`Restored revision ${from} as revision ${to}`)}
  />
{/if}
