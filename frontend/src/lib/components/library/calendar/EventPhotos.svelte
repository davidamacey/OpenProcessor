<script lang="ts">
  /**
   * The photos of one event or trip, in the library's justified grid and tile, paged by the
   * served cursor. A press opens the photo in the viewer with the event as its list, so the
   * arrows stay inside the event. Selecting brings up the bulk bar every list has.
   */
  import LibraryBulkBar from '$components/library/LibraryBulkBar.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import FlatPhotoGrid from '$components/library/FlatPhotoGrid.svelte';
  import PhotoGridSkeleton from '$components/library/PhotoGridSkeleton.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import type { LibraryFilter, PhotoTile } from '$contracts/ts/libraryWire';
  import { getEventPhotos } from '$lib/api_libraryCalendar';
  import { FlatPhotoList } from '$lib/library/flatPhotoList.svelte';
  import { NO_FILTER } from '$lib/library/timelineStore.svelte';
  import { photoHref } from '$lib/library/viewerContext';
  import { listKey } from '$lib/listCache';
  import { createPager } from '$lib/pager.svelte';
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import { untrack } from 'svelte';

  interface Props {
    eventId: string;
  }
  let { eventId }: Props = $props();

  const filter = $derived<LibraryFilter>({ ...NO_FILTER, event: [eventId] });

  const photos = createPager<PhotoTile>({
    fetchPage: async (cursor) => {
      const res = await getEventPhotos(eventId, { cursor });
      return {
        items: res.photos,
        total: res.total,
        total_capped: res.total_capped,
        total_unknown: res.total_unknown,
        next_cursor: res.next_cursor,
      };
    },
    keyOf: (p) => p.image_id,
    cacheKey: () => listKey('/library/events/photos', { event: eventId }),
  });

  const list = new FlatPhotoList(
    'event',
    () => filter,
    () => void photos.loadFirst(),
    (photo) =>
      void goto(
        resolve(photoHref(photo.image_id, { context: 'timeline', filter }) as '/'),
      ),
  );

  $effect(() => {
    void eventId;
    untrack(() => {
      list.selection.clear();
      void photos.loadFirst({ restore: true });
    });
  });
  $effect(() => list.listen());
</script>

<div class="relative" data-testid="event-photos">
  <LibraryBulkBar
    selection={list.selection}
    busy={list.busy}
    onact={(id, chosen) => void list.act(id, chosen)}
    parts={() => list.parts()}
  />
  {#if photos.loading}
    <div data-testid="event-photos-loading"><PhotoGridSkeleton /></div>
  {:else if photos.error && photos.items.length === 0}
    <ErrorState
      title="The photos did not load"
      message={photos.error}
      onretry={() => void photos.loadFirst()}
    />
  {:else if photos.items.length === 0}
    <EmptyState
      icon="library"
      title="No photos to show"
      description="Photos of this event that you can see appear here."
    />
  {:else}
    <FlatPhotoGrid pager={photos} {list} label="Photos of this event" />
    {#if photos.hasMore}
      <InfiniteFooter
        shown={photos.items.length}
        total={photos.total}
        capped={photos.totalCapped}
        unknown={photos.totalUnknown}
        noun="photos"
        loading={photos.loadingMore}
        error={photos.error}
        testid="event-photos-more"
        onmore={() => photos.loadMore()}
      />
    {/if}
  {/if}
</div>
