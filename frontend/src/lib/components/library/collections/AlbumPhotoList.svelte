<script lang="ts">
  /**
   * An album whose order the month timeline cannot show (oldest first, the order I set): its
   * photos as the album route serves them, a page at a time, in the library's justified grid and
   * tile. A press opens the viewer on the album's own list, so its arrows walk the same order.
   * No month headings or date scrubber (the order is not the calendar's), so "Select all" stands
   * in for a month's Select, with the timeline's Shift range and act keys.
   */
  import LibraryBulkBar from '$components/library/LibraryBulkBar.svelte';
  import FlatPhotoGrid from '$components/library/FlatPhotoGrid.svelte';
  import PhotoGridSkeleton from '$components/library/PhotoGridSkeleton.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Button from '$components/ui/Button.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import type { Album, LibraryFilter, PhotoTile } from '$contracts/ts/libraryWire';
  import { getAlbumPhotos } from '$lib/api_libraryCollections';
  import { pluralTotal } from '$lib/format/count';
  import { clearPadding } from '$lib/library/barClearance.svelte';
  import { FlatPhotoList } from '$lib/library/flatPhotoList.svelte';
  import type { Act } from '$lib/library/libraryActs';
  import { photoHref } from '$lib/library/viewerContext';
  import { NO_FILTER } from '$lib/library/timelineStore.svelte';
  import { listKey } from '$lib/listCache';
  import { createPager } from '$lib/pager.svelte';
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import { untrack, type Snippet } from 'svelte';

  interface Props {
    album: Album;
    back: { label: string; href: string };
    /** The album as the filter describes it: what a bulk act on the selection is told. */
    filter: LibraryFilter;
    actions: Snippet;
    empty: Snippet;
    selectionActs: Snippet<[{ run: (act: Act) => Promise<void>; busy: boolean }]>;
  }
  let { album, back, filter, actions, empty, selectionActs }: Props = $props();

  const albumId = untrack(() => album.album_id);
  const photos = createPager<PhotoTile>({
    fetchPage: async (cursor) => {
      const page = await getAlbumPhotos(albumId, cursor);
      return { ...page, items: page.photos };
    },
    keyOf: (p) => p.image_id,
    // A move or a change of the sort is a new revision: its kept rows are not this order.
    cacheKey: () =>
      listKey('/library/albums/photos', { album: albumId, revision: album.revision }),
  });
  void photos.loadFirst({ restore: true });

  const list = new FlatPhotoList(
    'album',
    () => filter,
    () => void photos.loadFirst(),
    (photo) =>
      void goto(
        resolve(
          photoHref(photo.image_id, {
            context: `album:${albumId}`,
            filter: NO_FILTER,
          }) as '/',
        ),
      ),
    {
      ids: () => photos.items.map((p) => p.image_id),
      // A count past the served cap is the album's own.
      total: () =>
        photos.totalCapped || photos.totalUnknown ? album.member_count : photos.total,
    },
  );
  $effect(() => list.listen());
  const allChosen = $derived(list.selection.months.has(list.scope));
</script>

{#snippet headerActions()}
  {@render actions()}
  {#if photos.loaded && photos.items.length > 0}
    <Button
      variant="ghost"
      icon={allChosen ? 'circle-check' : 'circle'}
      aria-pressed={allChosen}
      data-testid="album-select-all"
      onclick={() => (allChosen ? list.selection.clear() : list.selectAll())}
    >
      {allChosen ? 'Deselect all' : 'Select all'}
    </Button>
  {/if}
{/snippet}

<div
  class="flex h-full min-h-0 w-full max-w-page-wide flex-col"
  data-testid="album-photos"
>
  <PageShell width="full" class="relative pb-0">
    <PageHeader
      title={album.title}
      {back}
      actions={headerActions}
      description={photos.loaded && photos.total > 0
        ? [pluralTotal(photos.total, photos.totalCapped, 'photo'), album.description]
            .filter(Boolean)
            .join(' · ')
        : undefined}
    />
    <div class="md:pointer-events-none md:absolute md:inset-0">
      <LibraryBulkBar
        selection={list.selection}
        busy={list.busy}
        onact={(id, chosen) => void list.act(id, chosen)}
        parts={() => list.parts()}
      />
    </div>
  </PageShell>

  {#if !list.selection.empty}
    <div
      class="flex flex-wrap items-center gap-2 px-4 pb-2 md:px-gutter"
      role="toolbar"
      aria-label="Acts on the selected photos in this list"
      data-testid="list-selection-acts"
    >
      {@render selectionActs({
        run: (act) => list.act('list-act', act),
        busy: list.busy !== null,
      })}
    </div>
  {/if}

  <div
    class="min-w-0 flex-1 overflow-y-auto px-4 pb-6 md:px-gutter"
    style:padding-bottom={clearPadding()}
  >
    {#if photos.error && photos.items.length === 0}
      <ErrorState
        title="The photos of this album did not load"
        message={photos.error}
        onretry={() => void photos.loadFirst()}
      />
    {:else if !photos.loaded}
      <PhotoGridSkeleton />
    {:else if photos.items.length === 0 && !photos.hasMore}
      {@render empty()}
    {:else}
      <FlatPhotoGrid pager={photos} {list} label="Photos of {album.title}" />
      {#if photos.hasMore}
        <InfiniteFooter
          shown={photos.items.length}
          total={photos.total}
          capped={photos.totalCapped}
          unknown={photos.totalUnknown}
          noun="photos"
          loading={photos.loadingMore}
          error={photos.error}
          testid="album-photos-more"
          onmore={() => photos.loadMore()}
        />
      {/if}
    {/if}
  </div>
</div>
