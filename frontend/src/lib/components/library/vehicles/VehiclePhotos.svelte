<script lang="ts">
  /**
   * The photos of one vehicle, in timeline order (newest first), paged by the served cursor in the
   * library's justified grid and tile. The title is the vehicle's plate text, read from the server
   * with the photos. A photo opens in the viewer inside this list, with the plate boxes shown, so
   * the person lands on the reading. Selecting photos brings up the same bulk bar as every list.
   */
  import LibraryBulkBar from '$components/library/LibraryBulkBar.svelte';
  import PhotoGridSkeleton from '$components/library/PhotoGridSkeleton.svelte';
  import FlatPhotoGrid from '$components/library/FlatPhotoGrid.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import type { LibraryFilter, PhotoTile } from '$contracts/ts/libraryWire';
  import { getVehicle, getVehiclePhotos } from '$lib/api_libraryVehicles';
  import { pluralTotal } from '$lib/format/count';
  import { clearPadding } from '$lib/library/barClearance.svelte';
  import { FlatPhotoList } from '$lib/library/flatPhotoList.svelte';
  import { photoHref } from '$lib/library/viewerContext';
  import { NO_FILTER } from '$lib/library/timelineStore.svelte';
  import { listKey } from '$lib/listCache';
  import { createPager } from '$lib/pager.svelte';
  import { untrack } from 'svelte';
  import { backTo } from '$lib/projectPaths';

  interface Props {
    vehicleId: string;
  }
  let { vehicleId }: Props = $props();

  /** The vehicle's served plate text; null until it is read, or when it could not be. */
  let plate = $state<string | null>(null);

  const photos = createPager<PhotoTile>({
    fetchPage: async (cursor) => {
      const res = await getVehiclePhotos(vehicleId, { cursor });
      return {
        items: res.photos,
        total: res.total,
        total_capped: res.total_capped,
        total_unknown: res.total_unknown,
        next_cursor: res.next_cursor,
      };
    },
    keyOf: (p) => p.image_id,
    cacheKey: () => listKey('/library/vehicles/photos', { vehicle: vehicleId }),
  });

  // The viewer walks this list: its filter names the plate, so the arrows stay among the
  // vehicle's photos and the plate boxes open with each photo.
  const plateFilter = (): LibraryFilter =>
    plate
      ? { ...NO_FILTER, identity_text: plate, identity_text_match: 'exact' }
      : NO_FILTER;
  const open = (photo: { image_id: string }): void =>
    void goto(
      resolve(
        photoHref(photo.image_id, { context: 'timeline', filter: plateFilter() }) as '/',
      ),
    );
  const list = new FlatPhotoList(
    'vehicle',
    plateFilter,
    () => void photos.loadFirst(),
    open,
  );

  $effect(() => {
    void vehicleId;
    untrack(() => {
      list.selection.clear();
      void photos.loadFirst({ restore: true });
    });
    const reading = new AbortController();
    plate = null;
    void getVehicle(vehicleId, reading.signal).then(
      (v) => (plate = v.text),
      () => (plate = null),
    );
    return () => reading.abort();
  });
  $effect(() => list.listen());
</script>

<div
  class="flex h-full min-h-0 w-full max-w-page-wide flex-col"
  data-testid="vehicle-photos"
>
  <PageShell width="full" class="relative pb-0">
    <PageHeader
      title={plate ?? 'Photos of this vehicle'}
      description={photos.loaded && photos.total > 0
        ? pluralTotal(photos.total, photos.totalCapped, 'photo')
        : undefined}
      back={backTo('/library/vehicles')}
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

  <div
    class="min-w-0 flex-1 overflow-y-auto px-4 pb-6 md:px-gutter"
    style:padding-bottom={clearPadding()}
  >
    {#if photos.loading}
      <div data-testid="vehicle-photos-loading"><PhotoGridSkeleton /></div>
    {:else if photos.error && photos.items.length === 0}
      <ErrorState
        title="The photos did not load"
        message={photos.error}
        onretry={() => void photos.loadFirst()}
      />
    {:else if photos.items.length === 0}
      <EmptyState
        icon="car"
        title="No photos of this vehicle"
        description="Photos where this plate was read appear here."
      />
    {:else}
      <FlatPhotoGrid pager={photos} {list} label="Photos of this vehicle" />
      {#if photos.hasMore}
        <InfiniteFooter
          shown={photos.items.length}
          total={photos.total}
          capped={photos.totalCapped}
          unknown={photos.totalUnknown}
          noun="photos"
          loading={photos.loadingMore}
          error={photos.error}
          testid="vehicle-photos-more"
          onmore={() => photos.loadMore()}
        />
      {/if}
    {/if}
  </div>
</div>
