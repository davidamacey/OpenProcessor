<script lang="ts">
  import Button from '$components/ui/Button.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  /**
   * `/projects/combine` — the combine-projects wizard (OpenProcessor P4;
   * projects_plan.md §8). Global, like `/projects`: the target project does
   * not exist yet. State lives in `combineWizardController`; every count, error and
   * verdict on screen is the served preview's.
   */
  import { onMount } from 'svelte';
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import CombineIssueList from '$components/combine/CombineIssueList.svelte';
  import CombineMappingTable from '$components/combine/CombineMappingTable.svelte';
  import CombineOptions from '$components/combine/CombineOptions.svelte';
  import CombinePreviewSummary from '$components/combine/CombinePreviewSummary.svelte';
  import CombineSourcesStep from '$components/combine/CombineSourcesStep.svelte';
  import { createCombineWizard } from '$lib/combine/combineWizardController.svelte';
  import { formatBytes } from '$lib/format/bytes';
  import { formatCount } from '$lib/format/count';
  import { kindOf } from '$lib/projects/projectKind';
  import { listProjectPages } from '$lib/projects/projectPages';
  import type { ProjectSummary } from '$lib/types_projects';
  import { projectsStore } from '$stores/projects.svelte';
  import { toastStore } from '$stores/toast.svelte';
  import { backTo } from '$lib/projectPaths';

  const appName =
    (import.meta.env?.PUBLIC_APP_NAME as string | undefined) || 'Cropwright';

  // The store's list is one served page: the sources are every selectable project, paged in.
  let all = $state<ProjectSummary[]>([]);
  const wizard = createCombineWizard({
    projectOf: (slug) => all.find((p) => p.slug === slug) ?? null,
  });

  let confirmOpen = $state(false);

  onMount(() => {
    const ctrl = new AbortController();
    void listProjectPages({ selectable: true }, ctrl.signal).then(
      (rows) => (all = rows),
      () => {},
    );
    return () => {
      ctrl.abort();
      wizard.destroy();
    };
  });

  // A library is never a combine source (`source_is_library`): its photos leave by send to project.
  const candidates = $derived(
    all.filter((p) => p.selectable && p.status === 'active' && kindOf(p) !== 'library'),
  );
  const preview = $derived(wizard.preview);

  async function confirmStart(): Promise<void> {
    const started = await wizard.start();
    confirmOpen = false;
    if (!started) return;
    await projectsStore.refresh();
    toastStore.info(`Combining into "${started.target}".`);
    await goto(
      resolve('/projects/combine/[job_id]', {
        job_id: encodeURIComponent(started.job_id),
      }),
    );
  }
</script>

<div class="flex min-h-screen flex-col bg-surface-0 text-fg-1">
  <header class="flex h-12 shrink-0 items-center gap-4 border-b border-line px-4">
    <span class="text-body font-semibold tracking-tight">{appName}</span>
    <span class="text-fg-3">/</span>
    <a
      href={resolve('/projects')}
      class="inline-flex min-h-6 touch:min-h-11 items-center text-body text-fg-2 hover:text-white"
    >
      Projects
    </a>
  </header>

  <main class="mx-auto w-full max-w-5xl flex-1 space-y-6 p-4">
    <PageHeader
      title="Combine projects"
      description="Merge several projects into a new one. The sources are left untouched; the new project is created and filled in the background."
      back={backTo('/projects')}
    />

    <CombineSourcesStep
      {wizard}
      {candidates}
      slugPattern={projectsStore.limits?.slug_pattern ?? null}
    />

    {#if wizard.previewError}
      <p class="text-body text-danger-text" data-testid="combine-preview-error">
        {wizard.previewError}
      </p>
    {/if}

    {#if preview}
      <section class="space-y-3" data-testid="combine-step-mapping">
        <div class="flex items-center gap-3">
          <h2 class="text-body font-semibold text-fg-1">Class mapping</h2>
          <span class="grow"></span>
          <button
            type="button"
            class="btn btn-sm"
            data-testid="combine-reset-suggestions"
            onclick={() => wizard.resetToSuggestions()}
          >
            Reset to suggestions
          </button>
        </div>
        <p class="text-meta text-fg-3">
          Untouched rows follow the server's suggestions. A class is its name: a
          <em>create</em> row defines a target class and a <em>map</em> row points at one.
        </p>
        {#each preview.sources as s (s.project)}
          <CombineMappingTable {wizard} source={s} />
        {/each}
      </section>
    {/if}

    <CombineOptions {wizard} />

    {#if wizard.previewing && !preview}
      <p class="text-meta text-fg-3" data-testid="combine-previewing">Previewing…</p>
    {/if}
    {#if preview}
      <CombinePreviewSummary {preview} stale={wizard.stale || wizard.previewing} />
    {/if}

    <section class="space-y-2" data-testid="combine-step-start">
      {#if wizard.refusal}
        <div
          class="space-y-1 rounded border border-danger-line bg-danger-soft p-2 text-meta text-danger-text"
          data-testid="combine-start-refusal"
          data-code={wizard.refusal.code ?? ''}
        >
          <p>{wizard.refusal.message}</p>
          {#if wizard.refusal.report}
            <CombineIssueList
              testid="combine-refusal-report"
              issues={[
                ...wizard.refusal.report.errors,
                ...wizard.refusal.report.warnings,
              ].map((i) => ({
                code: i.code,
                id: i.id,
                severity: i.severity === 'warning' ? 'warning' : 'error',
                project: i.field,
                message: i.message,
                detail: i.detail,
              }))}
            />
          {/if}
          {#if wizard.refusal.jobs.length > 0}
            <ul class="list-inside list-disc">
              {#each wizard.refusal.jobs as j (j.id)}
                <li>{j.kind_label}: {j.label}</li>
              {/each}
            </ul>
          {/if}
        </div>
      {/if}
      <Button
        variant="primary"
        class="max-sm:w-full"
        data-testid="combine-start"
        disabled={!wizard.canStart}
        disabledReason={wizard.startBlockedReason ?? undefined}
        onclick={() => (confirmOpen = true)}
      >
        Combine projects…
      </Button>
      {#if wizard.startBlockedReason}
        <p class="text-meta text-fg-2" data-testid="combine-start-reason">
          {wizard.startBlockedReason}
        </p>
      {/if}
    </section>
  </main>
</div>

{#if confirmOpen && preview}
  <ConfirmDialog
    title="Combine these projects?"
    confirmLabel="Combine projects"
    busy={wizard.starting}
    onconfirm={() => void confirmStart()}
    oncancel={() => (confirmOpen = false)}
  >
    <p data-testid="combine-confirm-body">
      Creates project <code class="text-fg-1">{preview.target.slug}</code>
      from {wizard.sources.length} source{wizard.sources.length === 1 ? '' : 's'}:
      {formatCount(preview.target.projected_images)} images, {formatCount(
        preview.target.projected_items,
      )} items ({formatCount(preview.target.unclassed_items)} unclassed),
      {formatCount(preview.target.holdout_images)} test images,
      {(preview.target.classes ?? []).length} classes.
    </p>
    <p class="text-meta text-fg-2">
      Images to link: {formatBytes(preview.bytes?.to_link)} · to copy: {formatBytes(
        preview.bytes?.to_copy,
      )}. The sources are not changed. You can undo it later by deleting the target.
    </p>
  </ConfirmDialog>
{/if}
