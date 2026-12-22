<!--
  Lists the project's ingest profiles and activates one. Everything shown is
  served: the rows, the active flag and, on a refusal, the report's issue
  messages. "Activate anyway" appears only when the served report says
  `force_allowed`. Each row links to the profile's editor; "New profile" asks for a name and a
  main detector from the served list and opens the editor on the stored profile.
-->
<script lang="ts">
  import { tick } from 'svelte';
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import Button from '$components/ui/Button.svelte';
  import { apiErrorText } from '$lib/api_errors';
  import { createIngestProfile } from '$lib/api_detector';
  import { configErrorDetail, getConfigVocabulary } from '$lib/api_profiles';
  import ConfigIssueList from '$lib/components/config/ConfigIssueList.svelte';
  import { ingestProfileHref } from '$lib/detector/detectorToAdd';
  import type { IngestProfilePicker } from '$lib/detector/ingestProfilePickerController.svelte';
  import type { ValidationReport } from '$lib/types_config';
  import type { Choice } from '$lib/types_profiles';
  import { toastStore } from '$stores/toast.svelte';

  /** `detector`: one to add to a profile; each editor opened from here has it chosen. */
  let { ctl, detector = null }: { ctl: IngestProfilePicker; detector?: string | null } =
    $props();

  const editorPath = (name: string) => ingestProfileHref(name, detector);

  let creating = $state(false);
  let newName = $state('');
  let newModel = $state('');
  let choices = $state<Choice[]>([]);
  let createBusy = $state(false);
  let createError = $state<string | null>(null);
  let createReport = $state<ValidationReport | null>(null);

  async function openCreate(): Promise<void> {
    creating = true;
    newName = '';
    newModel = '';
    createError = null;
    createReport = null;
    try {
      choices = (await getConfigVocabulary(false)).detectors.map((d) => d.choice);
    } catch (e) {
      choices = [];
      createError = `Could not load the detector list: ${apiErrorText(e)}`;
    }
  }

  async function create(): Promise<void> {
    createBusy = true;
    createError = null;
    createReport = null;
    try {
      const doc = await createIngestProfile({
        name: newName.trim(),
        description: '',
        body: { detectors: [{ model: newModel }] },
      });
      creating = false;
      toastStore.success(`Created ${doc.name}`);
      await goto(resolve(editorPath(doc.name) as '/'));
    } catch (e) {
      const d = configErrorDetail(e);
      createError = d?.message ?? apiErrorText(e);
      createReport = d?.report ?? null;
    } finally {
      createBusy = false;
    }
  }

  const refusal = $derived(ctl.refusal);

  let section: HTMLElement | undefined = $state();
  let heading: HTMLElement | undefined = $state();
  let refusalEl: HTMLElement | undefined = $state();

  // An outcome moves keyboard focus to where it is shown, so a screen-reader
  // or keyboard user is never left on a control that has just unmounted.
  $effect(() => {
    if (refusal && refusalEl) refusalEl.focus();
  });

  $effect(() => {
    const name = ctl.activatedName;
    if (name === null) return;
    void tick().then(() => {
      const row = section?.querySelector<HTMLElement>(
        `[data-testid="ingest-profile-row"][data-name="${CSS.escape(name)}"]`,
      );
      (row ?? heading)?.focus();
    });
  });

  function activate(name: string, force = false): void {
    // The "Activate anyway" button unmounts the moment the refusal clears.
    if (force && ctl.activating === null) heading?.focus();
    void ctl.activate(name, force);
  }
</script>

<section
  class="surface space-y-3 p-4"
  data-testid="ingest-profile-picker"
  bind:this={section}
>
  <div class="flex flex-wrap items-center justify-between gap-2">
    <h2 class="text-body font-semibold" tabindex="-1" bind:this={heading}>
      Ingest profiles
    </h2>
    <Button
      size="sm"
      icon="plus"
      data-testid="ingest-profile-new"
      onclick={() => void openCreate()}
    >
      New profile
    </Button>
  </div>
  {#if detector}
    <p class="text-meta text-fg-2" data-testid="ingest-profile-detector-hint">
      To add <code class="text-fg-1">{detector}</code>, open a profile or create one. It
      is chosen under "Detector to add" there.
    </p>
  {/if}
  {#if ctl.loadError}
    <p
      class="text-meta text-danger-text"
      role="alert"
      data-testid="ingest-profiles-error"
    >
      {ctl.loadError}
    </p>
  {:else if ctl.list === null}
    <p class="text-meta text-fg-2">Loading ingest profiles.</p>
  {:else if ctl.list.profiles.length === 0}
    <p class="text-meta text-fg-2" data-testid="ingest-profiles-empty">
      No ingest profiles are stored for this project.
    </p>
  {:else}
    <ul
      class="divide-y divide-line"
      data-testid="ingest-profile-list"
      aria-busy={ctl.activating !== null || ctl.loading}
    >
      {#each ctl.list.profiles as p (p.name)}
        <li
          class="flex flex-wrap items-center gap-x-3 gap-y-1 py-2 text-meta"
          tabindex="-1"
          data-testid="ingest-profile-row"
          data-name={p.name}
          data-active={p.active}
        >
          <code class="text-fg-1">{p.name}</code>
          {#if p.revision !== null}<span class="text-fg-3">r{p.revision}</span>{/if}
          <span class="text-fg-2" data-testid="ingest-profile-models">
            {p.models_heading}
            {#each p.models as model, i (i)}
              {#if i > 0}<span class="px-1 text-fg-3" aria-hidden="true">+</span>{/if}
              <code class="text-fg-1">{model}</code>
            {/each}
          </span>
          <span class="grow"></span>
          {#if p.valid === false}
            <span
              class="basis-full rounded border border-danger/40 bg-danger/10 px-2 py-1 text-danger-text"
              data-testid="ingest-profile-invalid"
            >
              Cannot be used. {p.invalid_reason}
            </span>
          {:else}
            <a
              class="btn btn-sm"
              href={resolve(editorPath(p.name) as '/')}
              data-testid="ingest-profile-edit"
              aria-label="Edit {p.name}"
            >
              Edit
            </a>
            {#if p.active}
              <span
                class="rounded border border-success/40 bg-success/10 px-2 py-0.5 text-success-text"
                data-testid="ingest-profile-active-chip"
              >
                Active
              </span>
            {:else}
              <button
                type="button"
                class="btn btn-sm"
                data-testid="ingest-profile-activate"
                aria-label="{ctl.activating === p.name
                  ? 'Activating'
                  : 'Activate'} {p.name}"
                aria-disabled={ctl.activating !== null}
                onclick={() => activate(p.name)}
              >
                {ctl.activating === p.name ? 'Activating...' : 'Activate'}
              </button>
            {/if}
          {/if}
        </li>
      {/each}
    </ul>
  {/if}

  {#if refusal}
    <div
      class="space-y-2 rounded border border-danger/40 bg-danger/10 p-3 text-meta text-danger-text"
      data-testid="ingest-profile-refusal"
      role="alert"
      tabindex="-1"
      bind:this={refusalEl}
    >
      <p>
        <code>{refusal.name}</code> was not activated.
        {refusal.message}
      </p>
      {#if refusal.report}
        <ConfigIssueList
          issues={[...refusal.report.errors, ...refusal.report.warnings]}
          showField
        />
        {#if refusal.report.force_allowed}
          <button
            type="button"
            class="btn btn-sm"
            data-testid="ingest-profile-force"
            aria-disabled={ctl.activating !== null}
            onclick={() => activate(refusal.name, true)}
          >
            Activate anyway (the server allows overriding these errors)
          </button>
        {/if}
      {/if}
    </div>
  {/if}

  {#if ctl.followUpError}
    <p
      class="text-meta text-danger-text"
      role="alert"
      data-testid="ingest-profile-followup-error"
    >
      <code>{ctl.activatedName}</code> was activated, but refreshing the page failed. {ctl.followUpError}
    </p>
  {/if}

  <div role="status" data-testid="ingest-profile-status">
    {#if !refusal && ctl.lastValidation && ctl.lastValidation.warnings.length > 0}
      <div class="space-y-1 text-meta" data-testid="ingest-profile-warnings">
        <p class="text-warn-text">Activated, with warnings.</p>
        <ConfigIssueList issues={ctl.lastValidation.warnings} showField />
      </div>
    {/if}
  </div>
</section>

{#if creating}
  <ConfirmDialog
    title="New ingest profile"
    confirmLabel="Create profile"
    busy={createBusy}
    busyLabel="Creating"
    confirmDisabled={newName.trim() === '' || newModel === ''}
    onconfirm={() => void create()}
    oncancel={() => (creating = false)}
  >
    <label class="flex flex-col gap-1 text-meta text-fg-2">
      Profile name
      <input class="input" bind:value={newName} data-testid="new-profile-name" />
    </label>
    <label class="flex flex-col gap-1 text-meta text-fg-2">
      Main detector
      <select class="select" bind:value={newModel} data-testid="new-profile-model">
        <option value="">Choose a detector</option>
        {#each choices as c (c.id)}<option value={c.id}>{c.label}</option>{/each}
      </select>
    </label>
    <p class="text-meta text-fg-3">
      You can add more detectors after the profile is created.
    </p>
    {#if createError}
      <p class="text-danger-text" role="alert" data-testid="new-profile-error">
        {createError}
      </p>
    {/if}
    {#if createReport}
      <ConfigIssueList
        issues={[...createReport.errors, ...createReport.warnings]}
        showField
      />
    {/if}
  </ConfirmDialog>
{/if}
