<script lang="ts">
  /**
   * The photos of the locked folder in the library's grid and tile, paged by the served cursor,
   * with a search box of its own that looks inside the folder only. Selecting brings up the
   * move-out bar. Each page answers how long the folder stays open, which the door counts down;
   * a page refused as shut sends the door back to its PIN field. This component exists only while
   * the folder is open, so closing the folder removes every picture it drew.
   */
  import { untrack } from 'svelte';
  import FlatPhotoGrid from '$components/library/FlatPhotoGrid.svelte';
  import PhotoGridSkeleton from '$components/library/PhotoGridSkeleton.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import MoveOutBar from '$components/library/locked/MoveOutBar.svelte';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import type { PhotoTile } from '$contracts/ts/libraryWire';
  import { ApiError, structuredErrorCode } from '$lib/api_errors';
  import { listLockedPhotos } from '$lib/api_libraryLocked';
  import { pluralTotal } from '$lib/format/count';
  import { clearPadding } from '$lib/library/barClearance.svelte';
  import { FlatPhotoList } from '$lib/library/flatPhotoList.svelte';
  import { UNLOCK_ACT } from '$lib/library/lockedActs';
  import { NO_FILTER } from '$lib/library/timelineStore.svelte';
  import { createPager } from '$lib/pager.svelte';

  interface Props {
    /** A page answered the instant the folder is open until. */
    onextend: (until: string | null) => void;
    /** A page was refused because the folder is shut. */
    onshut: () => void;
  }
  let { onextend, onshut }: Props = $props();

  let typed = $state('');
  /** The words the list is searched for now; empty is the whole folder. */
  let searched = $state('');

  const photos = createPager<PhotoTile>({
    fetchPage: async (cursor) => {
      try {
        const page = await listLockedPhotos({ q: searched || null, cursor });
        onextend(page.elevated_until);
        return {
          items: page.photos,
          total: page.total,
          total_capped: page.total_capped,
          total_unknown: page.total_unknown,
          next_cursor: page.next_cursor,
        };
      } catch (e) {
        if (
          e instanceof ApiError &&
          structuredErrorCode(e.body) === 'locked_folder_locked'
        ) {
          onshut();
        }
        throw e;
      }
    },
    keyOf: (p) => p.image_id,
  });

  const list = new FlatPhotoList(
    'locked',
    () => NO_FILTER,
    () => void photos.loadFirst(),
  );

  $effect(() => {
    void searched;
    untrack(() => {
      list.selection.clear();
      void photos.loadFirst();
    });
  });
  $effect(() => list.listen());

  function search(e: SubmitEvent): void {
    e.preventDefault();
    searched = typed.trim();
  }
</script>

<div class="flex min-h-0 flex-1 flex-col" data-testid="locked-grid">
  <form class="mb-3 flex max-w-md items-center gap-2" role="search" onsubmit={search}>
    <label class="sr-only" for="locked-search">Search the locked folder</label>
    <input
      id="locked-search"
      class="input min-w-0 flex-1"
      type="search"
      placeholder="Search the locked folder"
      bind:value={typed}
      data-testid="locked-search"
    />
    <Button
      type="submit"
      icon="search"
      aria-label="Search"
      data-testid="locked-search-go"
    />
  </form>
  {#if photos.loaded && photos.total > 0}
    <p class="mb-2 text-meta text-fg-3" data-testid="locked-total">
      {pluralTotal(photos.total, photos.totalCapped, 'photo')}
    </p>
  {/if}
  <MoveOutBar
    selection={list.selection}
    busy={list.busy !== null}
    onmoveout={() => void list.act('move-out', UNLOCK_ACT)}
  />
  <div class="min-w-0 flex-1" style:padding-bottom={clearPadding()}>
    {#if photos.loading}
      <div data-testid="locked-loading"><PhotoGridSkeleton headings={false} /></div>
    {:else if photos.error && photos.items.length === 0}
      <ErrorState
        title="The photos did not load"
        message={photos.error}
        onretry={() => void photos.loadFirst()}
      />
    {:else if photos.items.length === 0}
      <EmptyState
        icon="lock"
        title={searched ? 'No photos match' : 'Nothing in the locked folder'}
        description={searched
          ? 'Nothing in the locked folder matches those words.'
          : 'Move photos here from the photo viewer or the selection bar.'}
      />
    {:else}
      <FlatPhotoGrid pager={photos} {list} label="Locked photos" />
      {#if photos.hasMore}
        <InfiniteFooter
          shown={photos.items.length}
          total={photos.total}
          capped={photos.totalCapped}
          unknown={photos.totalUnknown}
          noun="photos"
          loading={photos.loadingMore}
          error={photos.error}
          testid="locked-more"
          onmore={() => photos.loadMore()}
        />
      {/if}
    {/if}
  </div>
</div>
