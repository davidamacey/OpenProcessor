<script lang="ts">
  import ScrollRegion from '$components/ui/ScrollRegion.svelte';
  /**
   * Guarded delete. Opening it runs the served dry run
   * (`DELETE /projects/{slug}?dry_run=true`, writes nothing) and shows
   * what would go — directories, models, running jobs — plus the
   * served `blocking` reasons (`blocking_detail`'s message, or the bare
   * code when that's all that was served). While anything blocks, there
   * is no confirm field. Otherwise the operator types the slug and the
   * real delete sends it as `confirm`; any refusal (`project_protected`,
   * `project_busy`, `confirm_mismatch`, ...) renders its served message.
   * A dry run's served `referenced_by` rows (another project's active
   * profile uses a model this project shares) are listed; a 409 `in_use`
   * shows its served `projects` / `used_by`; a 503
   * `config_store_unavailable` shows its message with a Retry. No force
   * is offered for any of them.
   * Only offered at all when the project's served `deletable` is true.
   * `title` renames the action for a combine target ("Undo combine" —
   * undoing a combine is deleting the target, projects_plan §6); the dry
   * run, the typed slug and every refusal are unchanged.
   */
  import type { ProjectsAdmin } from '$lib/projects/projectsAdminController.svelte';
  import { usedByText } from '$lib/modelSharing';
  import { formatBytes } from '$lib/format/bytes';
  import type {
    DeleteDryRunResponse,
    ProjectErrorDetail,
    ProjectSummary,
  } from '$lib/types_projects';
  import { toastStore } from '$stores/toast.svelte';
  import Modal from '$components/Modal.svelte';

  interface Props {
    project: ProjectSummary | null;
    admin: ProjectsAdmin;
    onclose: () => void;
    title?: string;
  }
  let { project, admin, onclose, title }: Props = $props();

  let report = $state<DeleteDryRunResponse | null>(null);
  let dryRunError = $state<string | null>(null);
  let loadingReport = $state(false);
  let typed = $state('');
  let busy = $state(false);
  let errorText = $state<string | null>(null);
  let dryRunCode = $state<string | null>(null);
  let errorDetail = $state<ProjectErrorDetail | null>(null);
  let attempt = $state(0);

  $effect(() => {
    const p = project;
    void attempt;
    if (!p) return;
    report = null;
    dryRunError = null;
    dryRunCode = null;
    errorText = null;
    errorDetail = null;
    loadingReport = true;
    void admin.dryRunDelete(p).then((res) => {
      if (project?.slug !== p.slug) return;
      loadingReport = false;
      if (res.ok) report = res.report;
      else {
        dryRunError = res.message;
        dryRunCode = res.code;
      }
    });
  });

  $effect(() => {
    void project?.slug;
    typed = '';
  });

  /** The served projects behind a 409 `in_use`: `used_by` rows when
   *  served, else the bare `projects` slugs. */
  const inUseText = $derived.by(() => {
    const d = errorDetail;
    if (!d || d.error !== 'in_use') return null;
    if (d.used_by && d.used_by.length > 0) return usedByText(d.used_by);
    return d.projects && d.projects.length > 0 ? d.projects.join(', ') : null;
  });
  const canRetry = $derived(
    (errorDetail?.error ?? dryRunCode) === 'config_store_unavailable',
  );

  /** Served blocking reasons: the structured detail when served, else
   *  the bare codes. */
  const blocking = $derived.by(() => {
    if (!report) return [] as { code: string; message: string }[];
    if (report.blocking_detail && report.blocking_detail.length > 0)
      return report.blocking_detail;
    return report.blocking.map((code) => ({ code, message: code }));
  });
  const blocked = $derived(blocking.length > 0 || dryRunError !== null);

  async function submit(): Promise<void> {
    if (!project) return;
    busy = true;
    errorText = null;
    errorDetail = null;
    const res = await admin.remove(project, typed.trim());
    busy = false;
    if (res.ok) {
      toastStore.info(
        `"${res.project.display_name}" is ${admin.statusLabel(res.project.status).toLowerCase()}.`,
      );
      onclose();
    } else {
      errorText = res.message;
      errorDetail = res.detail;
    }
  }

  async function retry(): Promise<void> {
    if (report) await submit();
    else attempt += 1;
  }
</script>

{#if project}
  <Modal
    label={title ?? 'Delete project'}
    {onclose}
    panelClass="w-full max-w-lg rounded-lg border border-line bg-surface-0 p-5 shadow-2xl"
    data-testid="delete-project-dialog"
  >
    <h3 class="mb-1 text-title font-semibold" data-testid="delete-project-title">
      {title ? `${title}: ${project.display_name}?` : `Delete ${project.display_name}?`}
    </h3>
    <p class="mb-3 text-meta text-fg-2" data-testid="delete-project-slug-note">
      This permanently removes the project's data. Its slug
      <code class="text-fg-1">{project.slug}</code> is retired for good: no new project can
      be created with it, so use a different slug to start again.
    </p>

    {#if loadingReport}
      <p class="mb-3 text-meta text-fg-3">Checking what would be deleted…</p>
    {:else if dryRunError}
      <p
        class="mb-3 text-meta text-danger-text"
        data-testid="delete-project-dry-run-error"
      >
        {dryRunError}
      </p>
      {#if canRetry}
        <button
          type="button"
          class="btn mb-3"
          data-testid="delete-project-retry"
          onclick={retry}
        >
          Retry
        </button>
      {/if}
    {:else if report}
      <ScrollRegion
        label="What deleting removes"
        class="mb-3 max-h-56 rounded border border-line p-2 text-meta"
      >
        <p class="mb-1 text-fg-2">Would delete:</p>
        <ul class="space-y-0.5 text-fg-2" data-testid="delete-project-report">
          {#each report.dirs as d (d.path)}
            <li>
              directory <code>{d.path}</code> · {formatBytes(d.bytes)}
            </li>
          {/each}
          {#each report.promoted_models as m (m)}
            <li>model <code>{m}</code></li>
          {/each}
          {#if report.mlflow_experiment}
            <li>
              experiment <code>{report.mlflow_experiment}</code>
            </li>
          {/if}
        </ul>
        {#if report.running_jobs.length > 0}
          <p class="mt-2 text-warn-text">{report.running_jobs.length} running job(s)</p>
        {/if}
      </ScrollRegion>
      {#if report.referenced_by.length > 0}
        <div
          class="mb-3 rounded border border-warn-line bg-warn-soft px-2 py-1.5 text-meta text-warn-text"
          data-testid="delete-project-references"
        >
          <p class="mb-1 font-semibold">Used by other projects:</p>
          <ul class="list-inside list-disc">
            {#each report.referenced_by as r (`${r.project}/${r.profile ?? ''}`)}
              <li>
                <code>{r.project}</code> uses a shared model{r.profile
                  ? ' (profile '
                  : ''}{#if r.profile}<code>{r.profile}</code>){/if}
              </li>
            {/each}
          </ul>
        </div>
      {/if}
      {#if blocking.length > 0}
        <div
          class="mb-3 rounded border border-danger-line bg-danger-soft px-2 py-1.5 text-meta text-danger-text"
          data-testid="delete-project-blocking"
        >
          <p class="mb-1 font-semibold">Can't delete:</p>
          <ul class="list-inside list-disc">
            {#each blocking as b (b.code)}
              <li data-code={b.code}>{b.message}</li>
            {/each}
          </ul>
        </div>
      {/if}
    {/if}

    <form
      onsubmit={async (e) => {
        e.preventDefault();
        await submit();
      }}
    >
      {#if report && !blocked}
        <label class="mb-3 block text-body">
          <span class="mb-1 block text-meta text-fg-2">
            Type <code class="text-fg-1">{project.slug}</code> to confirm
          </span>
          <input
            type="text"
            bind:value={typed}
            autocomplete="off"
            data-testid="delete-project-confirm"
            class="w-full rounded-md border border-line-strong bg-surface-1 px-2 py-1.5 font-mono text-body text-fg-1 focus:border-danger focus:outline-none"
          />
        </label>
      {/if}
      {#if errorText}
        <p class="mb-3 text-meta text-danger-text" data-testid="delete-project-error">
          {errorText}
        </p>
      {/if}
      {#if inUseText}
        <p class="mb-3 text-meta text-fg-2" data-testid="delete-project-in-use">
          In use by: <code>{inUseText}</code>
        </p>
      {/if}
      <div class="flex items-center justify-end gap-2">
        {#if canRetry && report}
          <button
            type="button"
            class="btn"
            data-testid="delete-project-retry"
            onclick={retry}
            disabled={busy}
          >
            Retry
          </button>
        {/if}
        <button type="button" class="btn" onclick={onclose} disabled={busy}>
          Cancel
        </button>
        <button
          type="submit"
          class="btn border-danger-line text-danger-text hover:border-danger"
          data-testid="delete-project-submit"
          disabled={busy || !report || blocked || typed.trim() === ''}
        >
          {busy ? 'Deleting…' : 'Delete'}
        </button>
      </div>
    </form>
  </Modal>
{/if}
