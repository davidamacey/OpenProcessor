<script lang="ts">
  /**
   * Where the photos were taken, on the map: grid cells with counts that open as you zoom, down
   * to single photos. A cell opens the photos inside it (the search screen narrowed to the
   * area); a single photo opens in the viewer. Cells and counts are the server's; the basemap
   * comes from the tile address the server gives. Without a map (locations not stored, or no
   * photo has one) the card says why.
   */
  import { untrack } from 'svelte';
  import { goto, replaceState } from '$app/navigation';
  import { resolve } from '$app/paths';
  import { page } from '$app/state';
  import LibraryHomeLink from '$components/library/LibraryHomeLink.svelte';
  import MapView from '$components/map/MapView.svelte';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { apiErrorText } from '$lib/api_errors';
  import { getLibraryMapCells } from '$lib/api_map';
  import { plural } from '$lib/format/plural';
  import { filterQuery, libraryHref } from '$lib/library/libraryUrl';
  import { MapMetaStore } from '$lib/library/mapMetaStore.svelte';
  import { positionOf, withPosition, type MapPosition } from '$lib/map/viewUrl';
  import { searchHref } from '$lib/library/searchUrl';
  import { NO_FILTER } from '$lib/library/timelineStore.svelte';
  import { photoHref } from '$lib/library/viewerContext';
  import type { GeoBox, MapCellCollection, MapViewQuery } from '$lib/types_map';

  const mapMeta = new MapMetaStore();
  const meta = $derived(mapMeta.meta);
  let cells = $state<MapCellCollection | null>(null);
  let cellsError = $state<string | null>(null);
  let cellsCtrl: AbortController | null = null;

  let view: MapViewQuery = { zoom: 0 };
  // The area the map shows now, for "Show these photos" (null until the map has reported it).
  let shownBox = $state.raw<number[] | null>(null);

  /** The Photos timeline of the area on screen, in the dates the address names. */
  const timelineHref = $derived.by(() => {
    if (!shownBox) return null;
    const params = page.url.searchParams;
    const query = filterQuery({
      ...NO_FILTER,
      geo_bbox: shownBox,
      taken_from: params.get('from'),
      taken_to: params.get('to'),
    });
    return `${libraryHref('/library')}?${query}`;
  });

  // The map opens where the address says (Back from a cell or a pin lands here), and writes
  // where it stops into the address, replacing the entry so panning adds no history.
  const initial = untrack(() => positionOf(page.url.searchParams));
  const onmoved = (position: MapPosition): void => {
    const next = withPosition(new URL(page.url.href), position);
    void replaceState(resolve(`${next.pathname}${next.search}` as '/'), page.state);
  };

  async function onview(next: MapViewQuery): Promise<void> {
    view = next;
    const box = next.bbox?.split(',').map(Number);
    shownBox = box?.length === 4 && box.every(Number.isFinite) ? box : null;
    cellsCtrl?.abort();
    const ctrl = (cellsCtrl = new AbortController());
    try {
      const got = await getLibraryMapCells(view, ctrl.signal);
      if (ctrl.signal.aborted) return;
      cells = got;
      cellsError = null;
    } catch (e) {
      if (ctrl.signal.aborted) return;
      cellsError = apiErrorText(e);
    }
  }

  function oncell(cell: { bounds: GeoBox }): void {
    const { west, south, east, north } = cell.bounds;
    void goto(
      resolve(
        searchHref({
          q: '',
          filter: { ...NO_FILTER, geo_bbox: [west, south, east, north] },
        }) as '/',
      ),
    );
  }

  // The viewer walks the photos inside the area the map shows when a pin is pressed.
  const onpin = (imageId: string): void => {
    const box = view.bbox?.split(',').map(Number);
    const filter =
      box?.length === 4 && box.every(Number.isFinite)
        ? { ...NO_FILTER, geo_bbox: box }
        : NO_FILTER;
    void goto(resolve(photoHref(imageId, { context: 'timeline', filter }) as '/'));
  };

  $effect(() => {
    untrack(() => void mapMeta.load());
    return () => {
      mapMeta.dispose();
      cellsCtrl?.abort();
    };
  });
</script>

{#if mapMeta.status === 'loading'}
  <div class="h-[60vh] min-h-80" data-testid="places-map-loading">
    <Skeleton block class="h-full" />
  </div>
{:else if mapMeta.status === 'failed'}
  <ErrorState
    title="The map did not load"
    message={mapMeta.error ?? undefined}
    onretry={() => void mapMeta.load()}
  />
{:else if !meta || !meta.available || meta.n_located === 0}
  <EmptyState
    icon="map"
    title="No map yet"
    description={meta?.location_policy === 'drop'
      ? 'This library does not keep the places photos were taken, so there is nothing to draw.'
      : 'Photos with a location are drawn on the map. None of the photos in this library has one.'}
  >
    {#snippet action()}
      <LibraryHomeLink />
    {/snippet}
  </EmptyState>
{:else}
  <div class="mb-2 flex flex-wrap items-center justify-between gap-2">
    <p class="text-body text-fg-2" data-testid="places-map-counts">
      {plural(meta.n_located, 'photo')} with a location{meta.n_without_location > 0
        ? `, ${meta.n_without_location.toLocaleString()} without`
        : ''}
    </p>
    {#if timelineHref}
      <a
        class="btn touch:min-h-11"
        href={resolve(timelineHref as '/')}
        data-testid="map-show-photos"
      >
        Show these photos
      </a>
    {:else}
      <Button
        disabled
        title="The map is still loading"
        class="touch:min-h-11"
        data-testid="map-show-photos"
      >
        Show these photos
      </Button>
    {/if}
  </div>
  {#if cellsError}
    <p class="mb-2 text-body text-danger-text" role="status">{cellsError}</p>
  {/if}
  <div class="flex h-[60vh] min-h-80 flex-col" data-testid="places-map">
    <MapView
      {meta}
      {cells}
      {initial}
      {onmoved}
      onview={(v) => void onview(v)}
      {oncell}
      {onpin}
    />
  </div>
{/if}
