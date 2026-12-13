<script lang="ts">
  /**
   * Where one plate was read, on the map (MapLibre GL JS, https://maplibre.org/maplibre-gl-js/docs/):
   * each served drive as a line (a gap over 30 minutes starts a new one) and every place as a dot that opens its photo, or its video at the second the vehicle came into view.
   * Positions, drives and the sentence for an empty map are the server's; the basemap comes from
   * the tile address the server gives. Without a map for the library, or without positions, the
   * card says why. A list of the drives below the map reads the same data for a screen reader.
   */
  import { onMount, untrack } from 'svelte';
  import type { GeoJSONSource, MapLayerMouseEvent } from 'maplibre-gl';
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import { createMap, tokenColour } from '$components/library/places/mapSetup';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { VehicleMap } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { getVehicleMap } from '$lib/api_libraryVehicles';
  import { MapMetaStore } from '$lib/library/mapMetaStore.svelte';
  import {
    driveBounds,
    driveLines,
    drivePoints,
    driveSummary,
  } from '$lib/library/vehiclesView';

  interface Props {
    vehicleId: string;
    /** The plate text: the viewer a place opens is narrowed by it, as a sighting's is. */
    plate: string;
  }
  let { vehicleId, plate }: Props = $props();

  /** What a GeoJSON source takes. */
  type GeoData = Parameters<GeoJSONSource['setData']>[0];

  const mapMeta = new MapMetaStore();
  let status = $state<'loading' | 'failed' | 'ready'>('loading');
  let failure = $state('');
  let served = $state.raw<VehicleMap | null>(null);
  let container = $state<HTMLDivElement>();
  let noWebgl = $state(false);

  async function load(signal?: AbortSignal): Promise<void> {
    status = 'loading';
    try {
      const got = await getVehicleMap(vehicleId, signal);
      if (signal?.aborted) return;
      served = got;
      status = 'ready';
    } catch (e) {
      if (signal?.aborted) return;
      failure = apiErrorText(e);
      status = 'failed';
    }
  }

  onMount(() => {
    void mapMeta.load();
    return () => mapMeta.dispose();
  });
  $effect(() => {
    void vehicleId;
    const ctrl = new AbortController();
    untrack(() => void load(ctrl.signal));
    return () => ctrl.abort();
  });

  const hasPoints = $derived(!!served && served.segments.some((s) => s.length > 0));
  const showMap = $derived(
    status === 'ready' &&
      hasPoints &&
      mapMeta.status === 'ready' &&
      !!mapMeta.meta?.available,
  );

  // The map is made once its box is in the page and the served drives are in; a new vehicle
  // replaces the map.
  $effect(() => {
    const box = container;
    const meta = mapMeta.meta;
    const drives = served;
    if (!showMap || !box || !meta || !drives) return;
    const made = createMap(
      box,
      meta,
      driveBounds(drives.segments),
      () => (noWebgl = true),
    );
    if (!made) return;
    made.on('load', () => {
      made.addSource('drives', {
        type: 'geojson',
        data: driveLines(drives.segments) as unknown as GeoData,
      });
      made.addLayer({
        id: 'drives',
        type: 'line',
        source: 'drives',
        layout: { 'line-join': 'round', 'line-cap': 'round' },
        paint: { 'line-color': tokenColour('--color-accent'), 'line-width': 3 },
      });
      made.addSource('places', {
        type: 'geojson',
        data: drivePoints(drives.segments, plate) as unknown as GeoData,
      });
      made.addLayer({
        id: 'places',
        type: 'circle',
        source: 'places',
        paint: {
          'circle-radius': 5,
          'circle-color': tokenColour('--color-accent'),
          'circle-stroke-width': 2,
          'circle-stroke-color': 'rgb(255, 255, 255)',
        },
      });
      // A place opens what the server says its sighting opens.
      made.on('click', 'places', (e: MapLayerMouseEvent) => {
        const href = e.features?.[0]?.properties?.href;
        if (typeof href === 'string') void goto(resolve(href as '/'));
      });
      made.on('mouseenter', 'places', () => (made.getCanvas().style.cursor = 'pointer'));
      made.on('mouseleave', 'places', () => (made.getCanvas().style.cursor = ''));
    });
    return () => {
      made.remove();
    };
  });
</script>

{#if status === 'loading' || mapMeta.status === 'loading'}
  <div data-testid="vehicle-map-loading"><Skeleton block class="h-80" /></div>
{:else if status === 'failed'}
  <ErrorState
    title="The map did not load"
    message={failure}
    onretry={() => void load()}
  />
{:else if mapMeta.status === 'failed'}
  <ErrorState
    title="The map did not load"
    message={mapMeta.error ?? undefined}
    onretry={() => void mapMeta.load()}
  />
{:else if !hasPoints}
  <EmptyState
    icon="map"
    title="No places to show"
    description={served?.note ?? 'No sighting of this plate has a position.'}
  />
{:else if !mapMeta.meta?.available}
  <EmptyState
    icon="map"
    title="No map for this library"
    description="The sightings still list when and where each plate was read."
  />
{:else if served}
  <div class="flex flex-col gap-3" data-testid="vehicle-map">
    {#if noWebgl}
      <p
        class="surface p-6 text-body text-warn-text"
        role="status"
        data-testid="map-webgl-unsupported"
      >
        The map needs WebGL2, which this browser could not start. The list below still
        says where the plate was read.
      </p>
    {/if}
    <div
      bind:this={container}
      class:hidden={noWebgl}
      class="h-80 w-full rounded-card border border-line md:h-[60vh]"
      role="application"
      aria-label="Map of the places this plate was read"
      data-testid="vehicle-map-canvas"
    ></div>
    <p class="text-body text-fg-2" data-testid="vehicle-map-summary">
      {driveSummary(served.segments)}{served.thinned
        ? ' Some places are left out to keep the map clear.'
        : ''}
    </p>
  </div>
{/if}

<style>
  /* axe link-in-text-block: MapLibre's attribution links are only distinguishable by colour. */
  :global(.maplibregl-ctrl-attrib a) {
    text-decoration: underline;
  }
</style>
