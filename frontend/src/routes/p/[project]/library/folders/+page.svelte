<script lang="ts">
  /**
   * Folders: the library's folders, one level at a time, with the photos each holds. A folder
   * with folders inside opens them (the path is in the address, so a level can be shared and
   * Back steps out of it); "Show photos" opens a folder's photos as the Photos timeline
   * narrowed by it. The sentence under the title and the note about the timeline's count are
   * the server's.
   */
  import { untrack } from 'svelte';
  import { resolve } from '$app/paths';
  import { page } from '$app/state';
  import FolderBreadcrumb from '$components/library/folders/FolderBreadcrumb.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import FolderTree from '$components/library/folders/FolderTree.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { FolderNode } from '$contracts/ts/libraryWire';
  import { getFolders } from '$lib/api_libraryBrowse';
  import { folderPhotosHref, foldersHref, trailOfPath } from '$lib/library/folderTrail';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { listKey } from '$lib/listCache';
  import { createPager } from '$lib/pager.svelte';
  import { backLabel } from '$lib/projectPaths';

  const path = $derived(page.url.searchParams.get('path') ?? '');

  // What the first page says about the level; shown only for the path it was read for.
  let said = $state<{ path: string; sentence: string; note: string | null } | null>(null);
  const pager = createPager<FolderNode>({
    fetchPage: async (cursor) => {
      const at = path;
      const res = await getFolders(at, cursor);
      if (cursor === null)
        said = { path: at, sentence: res.sentence, note: res.timeline_note };
      return {
        items: res.folders,
        total: res.total,
        total_capped: res.total_capped,
        total_unknown: res.total_unknown,
        next_cursor: res.next_cursor,
      };
    },
    keyOf: (n) => n.path,
    cacheKey: () => listKey('/library/folders', { path }),
  });
  $effect(() => {
    void path;
    untrack(() => void pager.loadFirst({ restore: true }));
  });
  const here = $derived(said?.path === path ? said : null);
  // One level up; the breadcrumb below the title still shows every level.
  const back = $derived.by(() => {
    if (path === '') return undefined;
    const trail = trailOfPath(path);
    return {
      label:
        trail.length > 1 ? trail[trail.length - 2]!.name : backLabel('/library/folders'),
      href: foldersHref(trail.length > 1 ? trail[trail.length - 2]!.path : ''),
    };
  });
</script>

<PageShell width="full">
  <PageHeader title="Folders" description={here?.sentence} {back}>
    {#snippet actions()}
      {#if path !== ''}
        <a
          class="btn btn-primary"
          href={resolve(folderPhotosHref(path) as '/')}
          data-testid="folder-show-photos"
        >
          Show photos in this folder
        </a>
      {/if}
    {/snippet}
  </PageHeader>

  <FolderBreadcrumb {path} />
  {#if here?.note}
    <p class="mb-3 text-meta text-fg-2" data-testid="folders-note">{here.note}</p>
  {/if}

  {#if pager.loading}
    <div data-testid="folders-loading"><Skeleton lines={6} /></div>
  {:else if pager.error && pager.items.length === 0}
    <ErrorState
      title="Your folders did not load"
      message={pager.error}
      onretry={() => void pager.loadFirst()}
    />
  {:else if pager.items.length === 0}
    <EmptyState
      icon="folders"
      title={path === '' ? 'No folders yet' : 'No folders inside this folder'}
      description={path === ''
        ? 'Photos you add from a folder or upload appear here, by the folder they came from.'
        : 'Show the photos in this folder, or go back to see the other folders.'}
    >
      {#snippet action()}
        <a
          class="btn"
          href={resolve((path === '' ? libraryHref('/library') : foldersHref('')) as '/')}
        >
          {path === '' ? 'Go to Photos' : 'Show all folders'}
        </a>
      {/snippet}
    </EmptyState>
  {:else}
    <FolderTree {pager} />
    {#if pager.hasMore}
      <InfiniteFooter
        shown={pager.items.length}
        total={pager.total}
        capped={pager.totalCapped}
        unknown={pager.totalUnknown}
        noun="folders"
        loading={pager.loadingMore}
        error={pager.error}
        testid="folders-more"
        onmore={() => pager.loadMore()}
      />
    {/if}
  {/if}
</PageShell>
