<script lang="ts">
  import AboutModal from '$components/AboutModal.svelte';
  import AccountMenu from '$components/account/AccountMenu.svelte';
  import AppLogo from '$components/AppLogo.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import CopyId from '$components/ui/CopyId.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  /**
   * `/projects` — the global project management page (not
   * project-scoped). Lists the served projects (the server decides which
   * statuses are listed; archived ones only with "Show archived") and the
   * P3 lifecycle actions: create, edit,
   * archive / unarchive, copy settings, delete. Every action is offered
   * from served flags alone:
   *
   * - Open, Edit: `selectable`
   * - Copy settings: `writable`
   * - Archive: `archivable`; Unarchive: `unarchivable`
   * - Delete: `deletable`
   * - Pause / Resume pipeline: `writable`, once the row's served pause
   *   state (`GET {prefix}/pause`, read for every `selectable` row) has
   *   loaded; the button offered is the opposite of the served `paused`
   * - Combine projects: always offered; the backend mounts the combine router
   *   unconditionally, so there is nothing to probe
   * - A project the server says came from a combine (`origin.kind ===
   *   'combine'` with a `job_id`) links to that job, and its delete is
   *   labelled "Undo combine" (undoing a combine is deleting the target)
   *
   * State and writes live in `projectsAdminController.svelte.ts`.
   */
  import { onMount, tick } from 'svelte';
  import { page } from '$app/state';
  import { resolve } from '$app/paths';
  import CloneSettingsDialog from '$components/projects/CloneSettingsDialog.svelte';
  import CreateProjectDialog from '$components/projects/CreateProjectDialog.svelte';
  import { MediaQuery } from 'svelte/reactivity';
  import Menu, { type MenuItem } from '$components/ui/Menu.svelte';
  import DeleteProjectDialog from '$components/projects/DeleteProjectDialog.svelte';
  import EditProjectDialog from '$components/projects/EditProjectDialog.svelte';
  import PauseProjectDialog from '$components/projects/PauseProjectDialog.svelte';
  import { formatCount } from '$lib/format/count';
  import { backTo, projectHref } from '$lib/projectPaths';
  import { createKindOf } from '$lib/projects/spaceSwitch';
  import {
    createProjectsAdmin,
    type ActionResult,
  } from '$lib/projects/projectsAdminController.svelte';
  import { subscribeGlobalEvents } from '$lib/sse';
  import type { ProjectSummary } from '$lib/types_projects';
  import { projectsStore } from '$stores/projects.svelte';
  import { toastStore } from '$stores/toast.svelte';

  let aboutOpen = $state(false);

  const appName =
    (import.meta.env?.PUBLIC_APP_NAME as string | undefined) || 'Cropwright';

  const COLUMN_HELP = {
    images: 'Photos and video frames in the project',
    items: 'Objects found in the images',
    validated: 'Items whose class a person has confirmed',
  } as const;
  const admin = createProjectsAdmin();

  // `?create=<kind>` is the space switch's "no project of that kind yet" link: it opens the
  // create dialog on that kind.
  const askedKind = createKindOf(page.url.searchParams);
  let createOpen = $state(askedKind !== null);

  let createButton = $state<HTMLButtonElement | null>(null);

  /** A link-opened dialog has no opener on this screen (the switch that was pressed is on the screen
   *  left behind, and this page has no top bar), so focus would fall to the body. APG modal dialog:
   *  when the invoker is gone, focus goes to the element that continues the work: "New project". */
  function closeCreate(): void {
    createOpen = false;
    if (askedKind === null) return;
    void tick().then(() => {
      if (document.activeElement && document.activeElement !== document.body) return;
      createButton?.focus();
    });
  }
  let editing = $state<ProjectSummary | null>(null);
  let cloning = $state<ProjectSummary | null>(null);
  let deleting = $state<ProjectSummary | null>(null);
  let pending = $state<string | null>(null);
  let pausing = $state<{ project: ProjectSummary; pause: boolean } | null>(null);

  onMount(() => {
    admin.start();
    void admin.load();
    // A served project.* event (deleted, created, ...) re-reads the list
    // at once; the controller's poll covers a missed event.
    const sub = subscribeGlobalEvents({ onEvent: () => void admin.load() });
    return () => {
      sub.close();
      admin.stop();
    };
  });

  /** The combine job a project was made by, when the server says so. */
  function combineJobOf(p: ProjectSummary): string | null {
    return p.origin?.kind === 'combine' && p.origin.job_id ? p.origin.job_id : null;
  }

  /** "Back to a project": the active one when there is one, else the
   *  served default. */
  const home = $derived(projectsStore.current ?? projectsStore.defaultProject);

  async function lifecycle(
    p: ProjectSummary,
    verb: string,
    act: (p: ProjectSummary) => Promise<ActionResult>,
  ): Promise<void> {
    pending = p.slug;
    const res = await act(p);
    pending = null;
    if (res.ok) {
      toastStore.success(
        `${verb} "${res.project.display_name}" — now ${admin.statusLabel(res.project.status).toLowerCase()}.`,
      );
    } else {
      toastStore.error(res.message);
    }
  }

  // Rows stack below md with the actions on the left, so the menu opens from its left edge.
  const wide =
    typeof matchMedia === 'function' ? new MediaQuery('min-width: 768px') : null;

  /** The row's More menu: only the actions the served flags allow. */
  function rowMenu(p: ProjectSummary): MenuItem[] {
    const items: MenuItem[] = [];
    if (p.selectable)
      items.push({
        id: 'edit',
        label: 'Edit',
        testid: `project-edit-${p.slug}`,
        onselect: () => (editing = p),
      });
    if (p.writable) {
      items.push({
        id: 'clone',
        label: 'Copy settings',
        testid: `project-clone-${p.slug}`,
        onselect: () => (cloning = p),
      });
      items.push({
        id: 'pause',
        label: p.paused ? 'Resume pipeline' : 'Pause pipeline',
        testid: `project-${p.paused ? 'resume' : 'pause'}-${p.slug}`,
        onselect: () => (pausing = { project: p, pause: !p.paused }),
      });
    }
    if (p.archivable)
      items.push({
        id: 'archive',
        label: 'Archive',
        testid: `project-archive-${p.slug}`,
        disabled: pending === p.slug,
        onselect: () => void lifecycle(p, 'Archived', admin.archive),
      });
    if (p.unarchivable)
      items.push({
        id: 'unarchive',
        label: 'Unarchive',
        testid: `project-unarchive-${p.slug}`,
        disabled: pending === p.slug,
        onselect: () => void lifecycle(p, 'Restored', admin.unarchive),
      });
    if (p.deletable)
      items.push({
        id: 'delete',
        label: combineJobOf(p) ? 'Undo combine' : 'Delete',
        testid: `project-delete-${p.slug}`,
        tone: 'danger',
        onselect: () => (deleting = p),
      });
    return items;
  }
</script>

<div class="flex min-h-screen flex-col bg-surface-0 text-fg-1">
  <header class="flex h-12 shrink-0 items-center gap-4 border-b border-line px-4">
    <button
      type="button"
      class="flex shrink-0 items-center gap-2 text-body font-semibold tracking-tight hover:text-white"
      onclick={() => (aboutOpen = true)}
      aria-label="About {appName}"
      data-testid="projects-about"
    >
      <AppLogo class="h-6 w-6 rounded border border-line-strong" />
      {appName}
    </button>
    <span class="grow"></span>
    <AccountMenu onabout={() => (aboutOpen = true)} />
  </header>

  <main class="mx-auto w-full max-w-5xl flex-1 p-4">
    <PageHeader
      title="Projects"
      back={home
        ? backTo('/dashboard', { slug: home.slug, name: home.display_name })
        : undefined}
    >
      {#snippet actions()}
        <a href={resolve('/projects/combine')} class="btn" data-testid="projects-combine">
          Combine projects…
        </a>
        <button
          type="button"
          class="btn btn-primary"
          data-testid="projects-create"
          bind:this={createButton}
          onclick={() => (createOpen = true)}
        >
          New project
        </button>
      {/snippet}
    </PageHeader>

    <div class="mb-3 flex flex-wrap items-center gap-3">
      <label class="flex min-h-6 touch:min-h-11 items-center gap-2 text-body text-fg-2">
        <input
          type="checkbox"
          checked={admin.includeArchived}
          data-testid="projects-include-archived"
          onchange={(e) =>
            void admin.setIncludeArchived((e.currentTarget as HTMLInputElement).checked)}
        />
        Show archived
      </label>
      <label class="flex min-w-0 items-center gap-2 text-body text-fg-2">
        Find a project
        <input
          type="search"
          class="min-w-0 max-w-56 grow rounded border border-line-strong bg-surface-0 px-2 py-1 text-body text-fg-1"
          data-testid="projects-search"
          value={admin.query}
          oninput={(e) => admin.type(e.currentTarget.value)}
        />
      </label>
      <label class="flex items-center gap-2 text-body text-fg-2">
        Status
        <select
          class="select"
          data-testid="projects-status-filter"
          value={admin.statusFilter}
          onchange={(e) => void admin.setStatusFilter(e.currentTarget.value)}
        >
          <option value="">Any status</option>
          {#each admin.statusOptions as st (st.id)}
            <option value={st.id}>{st.label}</option>
          {/each}
        </select>
      </label>
      <label class="flex items-center gap-2 text-body text-fg-2">
        Sort by
        <select
          class="select"
          data-testid="projects-sort"
          value={admin.sort}
          onchange={(e) => void admin.setSort(e.currentTarget.value)}
        >
          {#each admin.sortOptions as o (o.id)}
            <option value={o.id}>{o.label}</option>
          {/each}
        </select>
      </label>
    </div>

    {#if admin.loadError && admin.list.length === 0}
      <ErrorState
        title="Your projects did not load"
        message={admin.loadError}
        onretry={() => void admin.load()}
      />
    {:else if admin.loading && admin.list.length === 0}
      <div data-testid="projects-loading"><Skeleton lines={6} /></div>
    {:else}
      {#if admin.loadError && !admin.hasMore}
        <p class="mb-3 text-body text-danger-text" data-testid="projects-load-error">
          {admin.loadError}
        </p>
      {/if}

      <div class="relative rounded border border-line">
        <table class="w-full text-body max-md:block" data-testid="projects-table">
          <thead class="bg-surface-1 text-left text-meta text-fg-2 max-md:hidden">
            <tr>
              <th class="px-3 py-2 font-normal">Project</th>
              <th class="px-3 py-2 font-normal">Status</th>
              <th class="px-3 py-2 text-right font-normal" title={COLUMN_HELP.images}>
                Images
              </th>
              <th class="px-3 py-2 text-right font-normal" title={COLUMN_HELP.items}>
                Items
              </th>
              <th class="px-3 py-2 text-right font-normal" title={COLUMN_HELP.validated}>
                Validated
              </th>
              <th class="px-3 py-2 font-normal"><span class="sr-only">Actions</span></th>
            </tr>
          </thead>
          <tbody class="max-md:block">
            {#each admin.list as p (p.slug)}
              <tr
                class="border-t border-line align-top max-md:flex max-md:flex-wrap max-md:items-center max-md:gap-x-3 max-md:py-1"
                data-testid="project-row-{p.slug}"
              >
                <td class="px-3 py-2 max-md:w-full">
                  <div class="flex flex-wrap items-center gap-1 text-fg-1">
                    {p.display_name}
                    {#if p.is_default}
                      <span class="rounded bg-surface-2 px-1 text-caption text-fg-2">
                        Default project
                      </span>
                    {/if}
                    <CopyId what="Project address" value={p.slug} />
                  </div>
                  {#if p.description}
                    <div class="mt-0.5 text-meta text-fg-2">{p.description}</div>
                  {/if}
                  {#if combineJobOf(p)}
                    <a
                      class="mt-0.5 inline-block text-meta text-accent-text hover:underline"
                      href={resolve('/projects/combine/[job_id]', {
                        job_id: encodeURIComponent(combineJobOf(p) ?? ''),
                      })}
                      data-testid="project-combine-job-{p.slug}"
                    >
                      Combine job
                    </a>
                  {/if}
                </td>
                <td class="px-3 py-2 max-md:w-auto max-md:py-1">
                  <div class="flex flex-wrap items-center gap-1">
                    <span
                      class="rounded px-1.5 py-0.5 text-meta {p.status === 'active'
                        ? 'bg-success-soft text-success-text'
                        : 'bg-warn-soft text-warn-text'}"
                      data-testid="project-status-{p.slug}"
                    >
                      {admin.statusLabel(p.status)}
                    </span>
                    {#if p.paused}
                      <span
                        class="rounded bg-warn-soft px-1.5 py-0.5 text-meta text-warn-text"
                        title="Pipeline paused: workers skip this project until it's resumed"
                        data-testid="project-paused-{p.slug}"
                      >
                        paused
                      </span>
                    {/if}
                  </div>
                </td>
                <td
                  class="px-3 py-2 text-right tabular-nums max-md:w-auto max-md:py-1 max-md:text-left"
                >
                  <span
                    class="mr-1 text-meta text-fg-3 md:hidden"
                    title={COLUMN_HELP.images}
                  >
                    Images&#32;
                  </span>{formatCount(p.counts.images)}
                </td>
                <td
                  class="px-3 py-2 text-right tabular-nums max-md:w-auto max-md:py-1 max-md:text-left"
                >
                  <span
                    class="mr-1 text-meta text-fg-3 md:hidden"
                    title={COLUMN_HELP.items}
                  >
                    Items&#32;
                  </span>{formatCount(p.counts.items)}
                </td>
                <td
                  class="px-3 py-2 text-right tabular-nums max-md:w-auto max-md:py-1 max-md:text-left"
                >
                  <span
                    class="mr-1 text-meta text-fg-3 md:hidden"
                    title={COLUMN_HELP.validated}
                  >
                    Validated&#32;
                  </span>{formatCount(p.counts.validated)}
                </td>
                <td class="px-3 py-2 max-md:w-full max-md:py-1">
                  <div
                    class="flex flex-wrap items-center justify-end gap-1.5 max-md:justify-start md:flex-nowrap"
                  >
                    {#if p.selectable}
                      <a
                        data-sveltekit-preload-data="tap"
                        href={resolve(projectHref('/dashboard', p.slug))}
                        class="btn btn-sm"
                        aria-label="Open {p.display_name}"
                        data-testid="project-open-{p.slug}"
                      >
                        Open
                      </a>
                    {:else if p.status === 'building'}
                      <button
                        type="button"
                        class="btn btn-sm"
                        disabled
                        data-testid="project-building-{p.slug}"
                      >
                        Building…
                      </button>
                    {/if}
                    {#if rowMenu(p).length > 0}
                      <span data-testid="project-more-{p.slug}">
                        <Menu
                          label="More actions for {p.display_name}"
                          triggerIcon="ellipsis"
                          align={(wide?.current ?? true) ? 'end' : 'start'}
                          triggerClass="btn btn-sm"
                          items={rowMenu(p)}
                        />
                      </span>
                    {/if}
                  </div>
                </td>
              </tr>
            {:else}
              {#if !admin.loading}
                <tr>
                  <td colspan="7" class="px-3 py-6 text-center text-body text-fg-3">
                    No projects.
                  </td>
                </tr>
              {/if}
            {/each}
          </tbody>
        </table>
      </div>
      <div
        class="mt-2 flex items-center gap-3 text-meta text-fg-3"
        data-testid="projects-pager"
      >
        {#if admin.hasMore}
          <InfiniteFooter
            compact
            shown={admin.list.length}
            total={admin.total}
            capped={false}
            unknown={false}
            noun="projects"
            loading={admin.loading}
            error={admin.loadError}
            testid="projects-more"
            onmore={() => admin.more()}
          />
        {:else}
          <span>Showing {admin.list.length} of {admin.total}</span>
        {/if}
        {#if admin.sortCap !== null}
          <span data-testid="projects-sort-cap">
            Ranked among the {admin.sortCap} most recently updated.
          </span>
        {/if}
      </div>
    {/if}
  </main>
</div>

<CreateProjectDialog
  open={createOpen}
  {admin}
  initialKind={askedKind ?? 'workspace'}
  onclose={closeCreate}
/>
<EditProjectDialog project={editing} {admin} onclose={() => (editing = null)} />
<CloneSettingsDialog project={cloning} {admin} onclose={() => (cloning = null)} />
<DeleteProjectDialog
  project={deleting}
  {admin}
  title={deleting && combineJobOf(deleting) ? 'Undo combine' : undefined}
  onclose={() => (deleting = null)}
/>
<PauseProjectDialog
  target={pausing}
  onclose={() => (pausing = null)}
  onchanged={() => void admin.load()}
/>
<AboutModal open={aboutOpen} onclose={() => (aboutOpen = false)} {appName} />
