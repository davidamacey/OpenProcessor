<script lang="ts">
  /**
   * The library shell: the sidebar of every gallery screen and the screen beside it. Photos run
   * edge to edge, so the content column has no page width; each screen scrolls itself. It
   * opens only on a project the server marks a library; any other project gets a way out.
   */
  import { onMount, type Snippet } from 'svelte';
  import { beforeNavigate } from '$app/navigation';
  import { resolve } from '$app/paths';
  import HistoryPanel from '$components/library/history/HistoryPanel.svelte';
  import { undoLast } from '$components/library/history/undoLast';
  import { apiErrorText } from '$lib/api_errors';
  import LibrarySidebar from '$components/library/LibrarySidebar.svelte';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import type { LibrarySummary } from '$contracts/ts/libraryWire';
  import { getLibrarySummary } from '$lib/api_library';
  import { startLibraryLive } from '$lib/library/libraryLive';
  import { libraryPathOf } from '$lib/library/libraryUrl';
  import { rememberViewerOpener } from '$lib/library/viewerFocus';
  import { projectHref } from '$lib/projectPaths';
  import { keyboardStore } from '$stores/keyboard.svelte';
  import { libraryHistory } from '$stores/libraryHistory.svelte';
  import { projectsStore } from '$stores/projects.svelte';
  import { toastStore } from '$stores/toast.svelte';

  let { children }: { children: Snippet } = $props();

  const isLibrary = $derived(projectsStore.kind === 'library');
  let summary = $state<LibrarySummary | null>(null);

  // The photo viewer is a page of its own: remember what had focus as it opens (a tile, a pin,
  // a link), so closing it can give focus back to exactly that.
  const isPhoto = (pathname: string): boolean =>
    libraryPathOf(pathname)?.startsWith('/library/photo/') ?? false;
  beforeNavigate(({ from, to }) => {
    if (to && isPhoto(to.url.pathname) && !(from && isPhoto(from.url.pathname)))
      rememberViewerOpener(document.activeElement);
  });

  // The newest change of the caller's that is not undone, from any library screen; what was undone is
  // said in the server's words, a refusal (no signed-in person) as the server worded it.
  async function undoNewest(): Promise<void> {
    try {
      const undone = await undoLast();
      toastStore.success(
        undone === null
          ? 'Nothing to undo'
          : (undone.result.sentence ?? `Undone: ${undone.operation.label}`),
      );
    } catch (e) {
      toastStore.error(apiErrorText(e));
    }
  }
  onMount(() =>
    keyboardStore.registerAction('library.undo_last', () => void undoNewest(), 'library'),
  );

  // The screens follow the library as photos arrive (a phone's backup, an ingest), with no reload.
  $effect(() => {
    if (!isLibrary) return;
    void projectsStore.current?.slug;
    return startLibraryLive();
  });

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
      class="shrink-0 border-line px-3 py-2 max-md:flex max-md:items-center max-md:gap-2 max-md:[&>div]:min-w-0 max-md:[&>div]:flex-1 md:w-56 md:overflow-y-auto md:border-r md:py-4"
      data-testid="library-sidebar"
    >
      <LibrarySidebar {summary} />
    </aside>
    <div class="flex min-h-0 min-w-0 flex-1 flex-col">
      <div
        class="flex shrink-0 items-center justify-end gap-2 border-b border-line px-3 py-1"
        data-testid="library-toolbar"
      >
        <Button
          variant="ghost"
          size="sm"
          icon="history"
          aria-label="History"
          title="History"
          data-testid="library-history-button"
          onclick={() => libraryHistory.show()}
        />
      </div>
      <!-- Every screen starts at the pane's left edge: a narrow page (a form, a list) and a wide one
           (a photo grid) share one left edge, where centring each in a wide pane made it jump.
           The pane scrolls, so a keyboard reaches it (axe scrollable-region-focusable): it takes focus
           and has a name, which also lets arrow keys scroll a screen with nothing else to focus. It is
           positioned so a screen's hidden (`sr-only`, absolute) labels clip inside it instead of widening the page. -->
      <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
      <div
        class="relative flex min-h-0 min-w-0 flex-1 flex-col overflow-y-auto [&_[data-page-width]]:mx-0"
        role="region"
        aria-label="Library screen"
        tabindex="0"
        data-testid="library-pane"
      >
        {@render children()}
      </div>
    </div>
  </div>
  {#if libraryHistory.open}
    <HistoryPanel onclose={() => libraryHistory.hide()} />
  {/if}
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
