<script lang="ts">
  /**
   * The photos of one thing, newest first, paged by the served cursor in the library's justified
   * grid and tile. The title is the thing's served label, read from the server with the photos.
   * Selecting photos brings up the same bulk bar as every list.
   */
  import { resolve } from '$app/paths';
  import LibraryBulkBar from '$components/library/LibraryBulkBar.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import PhotoGridSkeleton from '$components/library/PhotoGridSkeleton.svelte';
  import FlatPhotoGrid from '$components/library/FlatPhotoGrid.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import type { PhotoTile } from '$contracts/ts/libraryWire';
  import { restoreScroll } from '$lib/actions/restoreScroll';
  import { getThing, getThingPhotos } from '$lib/api_libraryThings';
  import { pluralTotal } from '$lib/format/count';
  import { clearPadding } from '$lib/library/barClearance.svelte';
  import { FlatPhotoList } from '$lib/library/flatPhotoList.svelte';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { NO_FILTER } from '$lib/library/timelineStore.svelte';
  import { backClick } from '$lib/navigation/historyBack';
  import { listKey } from '$lib/listCache';
  import { createPager } from '$lib/pager.svelte';
  import { onDestroy, untrack } from 'svelte';

  interface Props {
    thingId: string;
  }
  let { thingId }: Props = $props();

  /** The thing's served label; null until it is read, or when it could not be. */
  let label = $state<string | null>(null);

  const photos = createPager<PhotoTile>({
    fetchPage: async (cursor) => {
      const res = await getThingPhotos(thingId, { cursor });
      return {
        items: res.photos,
        total: res.total,
        total_capped: res.total_capped,
        total_unknown: res.total_unknown,
        next_cursor: res.next_cursor,
      };
    },
    keyOf: (p) => p.image_id,
    cacheKey: () => listKey('/library/things/photos', { thing: thingId }),
  });
  let scroller = $state<HTMLElement | null>(null);
  onDestroy(() => photos.remember(scroller?.scrollTop ?? 0));

  const list = new FlatPhotoList(
    'thing',
    () => NO_FILTER,
    () => void photos.loadFirst(),
  );

  $effect(() => {
    void thingId;
    untrack(() => {
      list.selection.clear();
      void photos.loadFirst({ restore: true });
    });
    const reading = new AbortController();
    label = null;
    void getThing(thingId, reading.signal).then(
      (thing) => (label = thing.label),
      () => (label = null),
    );
    return () => reading.abort();
  });
  $effect(() => list.listen());
</script>

<div
  class="flex h-full min-h-0 w-full max-w-page-wide flex-col"
  data-testid="thing-photos"
>
  <PageShell width="full" class="relative pb-0">
    <PageHeader
      title={label ?? 'Photos of this thing'}
      description={photos.loaded && photos.total > 0
        ? pluralTotal(photos.total, photos.totalCapped, 'photo')
        : undefined}
    >
      {#snippet actions()}
        <a
          class="btn"
          href={resolve(libraryHref('/library/things') as '/')}
          onclick={backClick}
          data-testid="all-things"
        >
          <Icon name="arrow-left" size={16} />
          All things
        </a>
      {/snippet}
    </PageHeader>
    <div class="md:pointer-events-none md:absolute md:inset-0">
      <LibraryBulkBar
        selection={list.selection}
        busy={list.busy}
        onact={(id, chosen) => void list.act(id, chosen)}
        parts={() => list.parts()}
      />
    </div>
  </PageShell>

  <div
    bind:this={scroller}
    use:restoreScroll={{ top: photos.restoredScroll, ready: photos.loaded }}
    class="min-w-0 flex-1 overflow-y-auto px-4 pb-6 md:px-gutter"
    style:padding-bottom={clearPadding()}
  >
    {#if photos.loading}
      <div data-testid="thing-photos-loading"><PhotoGridSkeleton /></div>
    {:else if photos.error && photos.items.length === 0}
      <ErrorState
        title="The photos did not load"
        message={photos.error}
        onretry={() => void photos.loadFirst()}
      />
    {:else if photos.items.length === 0}
      <EmptyState
        icon="things"
        title="No photos in this thing"
        description="Photos recognised as this thing appear here."
      >
        {#snippet action()}
          <a class="btn" href={resolve(libraryHref('/library/things') as '/')}>
            Back to things
          </a>
        {/snippet}
      </EmptyState>
    {:else}
      <FlatPhotoGrid photos={photos.items} {list} />
      {#if photos.hasMore}
        <InfiniteFooter
          shown={photos.items.length}
          total={photos.total}
          capped={photos.totalCapped}
          unknown={photos.totalUnknown}
          noun="photos"
          loading={photos.loadingMore}
          error={photos.error}
          testid="thing-photos-more"
          onmore={() => photos.loadMore()}
        />
      {/if}
    {/if}
  </div>
</div>
