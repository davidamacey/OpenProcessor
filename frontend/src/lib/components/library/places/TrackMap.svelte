<script lang="ts">
  /**
   * One track on the map (MapLibre GL JS, https://maplibre.org/maplibre-gl-js/docs/): its line,
   * a marker on the point the time slider is on, and a pin for every photo taken along it. The
   * marker and the pins are real buttons placed on the map (DOM markers), so they are reachable
   * by keyboard and named for a screen reader; a pin opens the photo in the viewer. The basemap
   * comes from the tile address the server gives. Positions are the server's: the marker only
   * ever sits on a served point.
   */
  import { onMount } from 'svelte';
  import {
    GPUInitializationError,
    Map as MapLibreMap,
    Marker,
    NavigationControl,
    setWorkerUrl,
    type GeoJSONSource,
  } from 'maplibre-gl';
  // MapLibre 6 looks for its worker file next to the bundled library chunk, where Vite does
  // not emit it; handing Vite the file makes the build copy it and gives its served URL.
  import workerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?url';
  import 'maplibre-gl/dist/maplibre-gl.css';
  import type { PhotoAlong, Track, TrackPoint } from '$contracts/ts/libraryWire';
  import { formatUtc } from '$lib/library/trackTime';
  import { rememberViewerOpener } from '$lib/library/viewerFocus';
  import type { MapMeta } from '$lib/types_map';

  interface Props {
    meta: MapMeta;
    track: Track;
    /** The point the slider is on; no marker without one. */
    position: TrackPoint | null;
    onpin: (imageId: string) => void;
  }
  let { meta, track, position, onpin }: Props = $props();

  /** What a GeoJSON source takes; the served line is already a GeoJSON LineString. */
  type GeoData = Parameters<GeoJSONSource['setData']>[0];

  /** Pins drawn on the map; the photos beyond it are still listed beside the map. */
  const MAX_PINS = 500;

  let container: HTMLDivElement;
  let map: MapLibreMap | null = null;
  let marker: Marker | null = null;
  let noWebgl = $state(false);
  let ready = $state(false);

  /** A colour token of app.css as MapLibre reads it (it takes `rgb(r, g, b)`). */
  function tokenColour(name: string): string {
    const raw = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    const parts = raw.match(/\d+(\.\d+)?/g);
    return parts && parts.length >= 3 ? `rgb(${parts.slice(0, 3).join(',')})` : raw;
  }

  function pinElement(photo: PhotoAlong): HTMLButtonElement {
    // The button is a 24 px target (WCAG 2.2, 2.5.8) around a smaller dot.
    const el = document.createElement('button');
    el.type = 'button';
    el.className =
      'group flex size-6 cursor-pointer items-center justify-center rounded-full';
    const dot = document.createElement('span');
    dot.className =
      'pointer-events-none size-4 rounded-full border-2 border-white bg-surface-3 shadow-e2 group-hover:bg-accent group-focus-visible:bg-accent';
    el.append(dot);
    const label = `Open the photo taken at ${formatUtc(Date.parse(photo.taken_utc))}`;
    el.setAttribute('aria-label', label);
    el.title = label;
    el.dataset.testid = 'track-pin';
    el.dataset.imageId = photo.image_id;
    el.addEventListener('click', () => {
      rememberViewerOpener(el);
      onpin(photo.image_id);
    });
    return el;
  }

  function markerElement(): HTMLDivElement {
    const el = document.createElement('div');
    el.className = 'size-5 rounded-full border-2 border-white bg-accent shadow-e2';
    el.dataset.testid = 'track-marker';
    return el;
  }

  onMount(() => {
    setWorkerUrl(workerUrl);
    const [west, south, east, north] = track.bbox as [number, number, number, number];
    try {
      map = new MapLibreMap({
        container,
        style: {
          version: 8,
          sources: {
            basemap: {
              type: 'raster',
              tiles: [meta.tile_url],
              tileSize: 256,
              attribution: meta.tile_attribution,
            },
          },
          layers: [{ id: 'basemap', type: 'raster', source: 'basemap' }],
        },
        bounds: [
          [west, south],
          [east, north],
        ],
        fitBoundsOptions: { padding: 48, maxZoom: Math.max(1, meta.max_zoom - 2) },
        maxZoom: meta.max_zoom + 3,
      });
    } catch (err) {
      if (!(err instanceof GPUInitializationError)) throw err;
      noWebgl = true;
      return;
    }
    const m = map;
    m.addControl(new NavigationControl({ showCompass: false }), 'top-right');
    m.on('error', (e) => {
      if (e.error instanceof GPUInitializationError) noWebgl = true;
    });
    m.on('load', () => {
      m.addSource('track', {
        type: 'geojson',
        data: { type: 'Feature', properties: {}, geometry: track.line } as GeoData,
      });
      m.addLayer({
        id: 'track-line',
        type: 'line',
        source: 'track',
        layout: { 'line-join': 'round', 'line-cap': 'round' },
        paint: { 'line-color': tokenColour('--color-accent'), 'line-width': 4 },
      });
      for (const photo of track.photos_along.slice(0, MAX_PINS)) {
        new Marker({ element: pinElement(photo) })
          .setLngLat([photo.lon, photo.lat])
          .addTo(m);
      }
      ready = true;
    });
    return () => {
      marker?.remove();
      marker = null;
      map?.remove();
      map = null;
      ready = false;
    };
  });

  $effect(() => {
    const point = position;
    if (!ready || !map) return;
    if (!point) {
      marker?.remove();
      marker = null;
      return;
    }
    marker ??= new Marker({ element: markerElement() })
      .setLngLat([point.lon, point.lat])
      .addTo(map);
    marker.setLngLat([point.lon, point.lat]);
    const el = marker.getElement();
    el.dataset.t = point.t_utc;
    el.dataset.lat = String(point.lat);
    el.dataset.lon = String(point.lon);
  });
</script>

{#if noWebgl}
  <p
    class="surface p-6 text-body text-warn-text"
    role="status"
    data-testid="map-webgl-unsupported"
  >
    The map needs WebGL2, which this browser could not start. The slider and the list of
    photos still work.
  </p>
{/if}
<div
  bind:this={container}
  class:hidden={noWebgl}
  class="min-h-80 w-full flex-1 rounded-card border border-line"
  data-testid="track-map"
  role="application"
  aria-label="Map of the track"
></div>

<style>
  /* axe link-in-text-block: MapLibre's attribution links are only distinguishable by colour. */
  :global(.maplibregl-ctrl-attrib a) {
    text-decoration: underline;
  }
</style>
