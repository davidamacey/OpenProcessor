<script lang="ts">
  /**
   * The library shell: the sidebar of every gallery screen and the screen beside it. Photos run
   * edge to edge, so the content column has no page width; each screen scrolls itself. It
   * opens only on a project the server marks a library; any other project gets a way out.
   */
  import type { Snippet } from 'svelte';
  import { resolve } from '$app/paths';
  import LibrarySidebar from '$components/library/LibrarySidebar.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import type { LibrarySummary } from '$contracts/ts/libraryWire';
  import { getLibrarySummary } from '$lib/api_library';
  import { projectHref } from '$lib/projectPaths';
  import { projectsStore } from '$stores/projects.svelte';

  let { children }: { children: Snippet } = $props();

  const isLibrary = $derived(projectsStore.kind === 'library');
  let summary = $state<LibrarySummary | null>(null);

  $effect(() => {
    if (!isLibrary) return;
    const ctrl = new AbortController();
    getLibrarySummary(ctrl.signal).then(
      (s) => (summary = s),
      // The counts are extras beside the labels: without them the sidebar still works.
      () => (summary = null),
    );
    return () => ctrl.abort();
  });
</script>

{#if isLibrary}
  <div class="flex h-full min-h-0 flex-col md:flex-row" data-testid="library-shell">
    <aside
      class="shrink-0 border-line px-3 pt-3 md:w-56 md:overflow-y-auto md:border-r md:py-4"
      data-testid="library-sidebar"
    >
      <LibrarySidebar {summary} />
    </aside>
    <div class="flex min-h-0 min-w-0 flex-1 flex-col overflow-y-auto">
      {@render children()}
    </div>
  </div>
{:else}
  <PageShell>
    <PageHeader title="Library" />
    <EmptyState
      icon="library"
      title="This project is not a photo library"
      description="Photos, albums and places live in a library project. Open one from the project switcher."
    >
      {#snippet action()}
        <a class="btn" href={resolve(projectHref('/dashboard'))}>Go to the dashboard</a>
      {/snippet}
    </EmptyState>
  </PageShell>
{/if}
