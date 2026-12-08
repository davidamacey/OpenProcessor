<script lang="ts">
  /**
   * `/p/<slug>` for a slug that isn't a project (unknown, deleted), or one
   * the server marks not `selectable` (e.g. `building`, `failed`,
   * `deleting`). A clear page with a way out — the project list, and the
   * default project when there is one — instead of a wall of scoped
   * errors. Everything shown is served: the status label, the default.
   */
  import { invalidateAll } from '$app/navigation';
  import { resolve } from '$app/paths';
  import { projectHref } from '$lib/projectPaths';
  import { projectsStore, type ProjectResolution } from '$stores/projects.svelte';

  interface Props {
    resolution: Exclude<ProjectResolution, { kind: 'ok' }>;
  }
  let { resolution }: Props = $props();

  const fallback = $derived(projectsStore.defaultProject);

  const POLL_MS = 3000;
  const building = $derived(
    resolution.kind === 'unavailable' && resolution.project.status === 'building',
  );
  const nowSelectable = $derived(
    resolution.kind === 'unavailable' &&
      projectsStore.list.find((p) => p.slug === resolution.project.slug)?.selectable ===
        true,
  );

  // A project that is still building opens by itself: keep the served list
  // fresh, and re-run the route load as soon as the server calls it selectable.
  $effect(() => {
    if (!building) return;
    const slug = resolution.kind === 'unavailable' ? resolution.project.slug : '';
    // The project may sit past the served first page: read it by slug after each refresh.
    const id = setInterval(
      () => void projectsStore.refresh().then(() => projectsStore.ensure(slug)),
      POLL_MS,
    );
    return () => clearInterval(id);
  });
  $effect(() => {
    if (nowSelectable) void invalidateAll();
  });
</script>

<div
  class="flex h-screen flex-col items-center justify-center gap-3 bg-surface-0 px-6 text-center text-fg-1"
  data-testid="project-unavailable"
>
  {#if resolution.kind === 'not_found'}
    <p class="text-title font-semibold">Project not found</p>
    <p class="max-w-md text-body text-fg-2">
      There is no project named <code class="text-fg-1">{resolution.slug}</code>.
    </p>
  {:else}
    <p class="text-title font-semibold">Project not available</p>
    <p class="max-w-md text-body text-fg-2">
      <span class="text-fg-1">{resolution.project.display_name}</span>
      (<code>{resolution.project.slug}</code>) is
      <span data-testid="project-unavailable-status">
        {projectsStore.statusLabel(resolution.project.status).toLowerCase()}
      </span> and can't be opened right now.
    </p>
  {/if}
  <div class="flex gap-2">
    <a
      href={resolve('/projects')}
      class="rounded border border-line-strong px-3 py-1.5 text-body hover:border-fg-3"
    >
      All projects
    </a>
    {#if fallback}
      <a
        data-sveltekit-preload-data="tap"
        href={resolve(projectHref('/dashboard', fallback.slug))}
        class="rounded border border-line-strong px-3 py-1.5 text-body hover:border-fg-3"
      >
        Open {fallback.display_name}
      </a>
    {/if}
  </div>
</div>
