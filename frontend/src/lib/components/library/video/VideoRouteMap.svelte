<script lang="ts" module>
  import type { VideoTrackPoint, VideoTrackSegment } from '$contracts/ts/libraryWire';

  /** A moment as `m:ss` (`h:mm:ss` from an hour), the way a player's time bar reads. */
  export function formatClock(seconds: number): string {
    const total = Math.max(0, Math.floor(Number.isFinite(seconds) ? seconds : 0));
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    const s = String(total % 60).padStart(2, '0');
    return h > 0 ? `${h}:${String(m).padStart(2, '0')}:${s}` : `${m}:${s}`;
  }

  /** The line of each segment as GeoJSON coordinates; a part of one point draws nothing. */
  function coordinates(parts: readonly (readonly VideoTrackPoint[])[]): number[][][] {
    return parts.filter((p) => p.length >= 2).map((p) => p.map((pt) => [pt.lon, pt.lat]));
  }

  /**
   * The served route cut at the seconds a transcode has ready: what is ready, and what is not
   * (it starts at the last ready point so the two meet). Without a cut everything is ready.
   */
  export function splitRoute(
    segments: readonly VideoTrackSegment[],
    readyS: number | null,
  ): { ready: number[][][]; pending: number[][][] } {
    if (readyS === null) {
      return { ready: coordinates(segments.map((s) => s.points)), pending: [] };
    }
    const ready: VideoTrackPoint[][] = [];
    const pending: VideoTrackPoint[][] = [];
    for (const { points } of segments) {
      let upTo = -1;
      points.forEach((p, i) => {
        if (p.t_s <= readyS) upTo = i;
      });
      ready.push(points.slice(0, upTo + 1));
      pending.push(points.slice(Math.max(upTo, 0)));
    }
    return { ready: coordinates(ready), pending: coordinates(pending) };
  }

  /** Every served point of every segment, in time order. */
  export function flatPoints(segments: readonly VideoTrackSegment[]): VideoTrackPoint[] {
    return segments.flatMap((s) => s.points).sort((a, b) => a.t_s - b.t_s);
  }

  /** The index of the last point at or before `t`; -1 before the first. */
  export function indexAtOrBefore(points: readonly VideoTrackPoint[], t: number): number {
    let lo = 0;
    let hi = points.length - 1;
    let found = -1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (points[mid]!.t_s <= t) {
        found = mid;
        lo = mid + 1;
      } else hi = mid - 1;
    }
    return found;
  }

  /** Arrow with Shift, Page Up and Page Down step this many served points. */
  const BIG_STEP = 10;

  /**
   * The served point a slider key goes to (APG slider keys), or null for a key that is not
   * one. `index` is the last point at or before the moment, `between` says the moment is
   * past it (so a step back lands on it).
   */
  export function keyTarget(
    key: string,
    shift: boolean,
    at: { index: number; between: boolean; count: number },
  ): number | null {
    const back = at.index + (at.between ? 1 : 0);
    const steps: Record<string, number> = {
      ArrowRight: at.index + (shift ? BIG_STEP : 1),
      ArrowUp: at.index + (shift ? BIG_STEP : 1),
      ArrowLeft: back - (shift ? BIG_STEP : 1),
      ArrowDown: back - (shift ? BIG_STEP : 1),
      PageUp: at.index + BIG_STEP,
      PageDown: back - BIG_STEP,
      Home: 0,
      End: at.count - 1,
    };
    const target = steps[key];
    return target === undefined ? null : Math.min(at.count - 1, Math.max(0, target));
  }
</script>

<script lang="ts">
  /**
   * A video's route on the map (MapLibre GL JS, https://maplibre.org/maplibre-gl-js/docs/): the
   * served line, the part already played, the part a transcode has not prepared yet (dashed) and
   * a draggable marker. The marker is a slider for the keyboard and for screen readers (WAI-ARIA
   * APG slider pattern: arrows step one served point, Shift ten, Home and End the ends;
   * MapLibre's own pixel-step arrow keys belong to its default marker and are not used). A drag
   * places the marker on the nearest spot of the drawn line and asks for that moment, at most
   * every 150 ms; the playhead is ignored until the drag ends so the marker never jumps back.
   * "Follow the video" eases the map to the marker when it leaves the middle of the view and
   * switches itself off when the person pans or zooms.
   */
  import { onMount, untrack } from 'svelte';
  import { type GeoJSONSource, type Map as MapLibreMap, Marker } from 'maplibre-gl';
  import { createMap, tokenColour } from '$components/library/places/mapSetup';
  import Button from '$components/ui/Button.svelte';
  import type { VideoTrack } from '$contracts/ts/libraryWire';
  import type { MapMeta } from '$lib/types_map';
  import {
    clampSeek,
    momentAt,
    playedLine,
    positionAt,
    projectTrack,
    type ProjectedPoint,
  } from './videoTrackSync';

  /** What a GeoJSON source takes. */
  type GeoData = Parameters<GeoJSONSource['setData']>[0];

  interface Props {
    meta: MapMeta;
    track: VideoTrack;
    /** The playhead in seconds, from the player. */
    t: number;
    duration: number | null;
    /** Seconds a transcode has ready; null when the whole video is. */
    readyS: number | null;
    /** The person moved the marker (a key, or a drag step): go to this moment. */
    onseek: (t: number) => void;
    onscrubstart: () => void;
    /** The drag ended on this moment. */
    onscrubend: (t: number) => void;
    /** The moment the marker shows, and whether it sits on a recorded position. */
    onmoment?: (moment: { t: number; fix: 'on' | 'none' }) => void;
  }
  let {
    meta,
    track,
    t,
    duration,
    readyS,
    onseek,
    onscrubstart,
    onscrubend,
    onmoment,
  }: Props = $props();

  /** A drag asks for a new moment at most this often. */
  const SEEK_EVERY_MS = 150;
  /** The played part is redrawn at most four times a second. */
  const PLAYED_EVERY_MS = 250;
  /** Following moves the map at most twice a second. */
  const FOLLOW_EVERY_MS = 500;
  /** Following starts once the marker is outside this middle share of the view. */
  const MIDDLE = 0.6;

  let container: HTMLDivElement;
  let map: MapLibreMap | null = null;
  let marker: Marker | null = null;
  let ready = $state(false);
  let noWebgl = $state(false);
  let follow = $state(false);
  let fix = $state<'on' | 'none'>('on');
  let shownT = $state(0);

  let dragging = false;
  let lastSeekAt = Number.NEGATIVE_INFINITY;
  let lastFollowAt = Number.NEGATIVE_INFINITY;
  let lastPlayedAt = Number.NEGATIVE_INFINITY;
  let playedTimer: ReturnType<typeof setTimeout> | null = null;
  let followTimer: ReturnType<typeof setTimeout> | null = null;
  let projected: ProjectedPoint[] | null = null;

  const flat = $derived(flatPoints(track.segments));

  function servedAt(moment: number): VideoTrackPoint | null {
    return flat[Math.max(0, indexAtOrBefore(flat, moment))] ?? null;
  }

  function spoken(moment: number): string {
    const speed = servedAt(moment)?.speed_mps;
    const rate =
      typeof speed === 'number'
        ? `, ${Math.round(speed * 3.6).toLocaleString()} km/h`
        : '';
    return `${formatClock(moment)} of ${formatClock(duration ?? 0)}${rate}`;
  }

  function describe(): void {
    const el = marker?.getElement();
    if (!el) return;
    el.dataset.t = String(shownT);
    el.dataset.fix = fix;
    el.setAttribute('aria-valuemax', String(duration ?? 0));
    el.setAttribute('aria-valuenow', String(Math.round(shownT)));
    el.setAttribute('aria-valuetext', spoken(shownT));
  }

  function markerElement(): HTMLDivElement {
    // A 32 px target (44 px on a phone; WCAG 2.2, 2.5.8) around the visible dot.
    const el = document.createElement('div');
    el.className =
      'group flex size-8 cursor-grab touch-none items-center justify-center rounded-full touch:size-11';
    const dot = document.createElement('span');
    dot.className =
      'pointer-events-none size-5 rounded-full border-2 border-white bg-accent shadow-e2 group-data-[fix=none]:bg-fg-3';
    el.append(dot);
    el.setAttribute('role', 'slider');
    el.tabIndex = 0;
    el.setAttribute('aria-label', 'Position on the route');
    el.setAttribute('aria-valuemin', '0');
    el.dataset.testid = 'video-marker';
    el.addEventListener('keydown', onkeydown);
    return el;
  }

  function place(moment: number): void {
    shownT = moment;
    const pos = positionAt(track.segments, moment, track.interpolate);
    if (pos) {
      marker?.setLngLat([pos.lon, pos.lat]);
      fix = pos.fix;
    }
    describe();
    onmoment?.({ t: moment, fix });
    drawPlayed();
    followMarker();
  }

  function playedData(): GeoData {
    const lines = playedLine(track.segments, shownT).map((points) =>
      points.map((p) => [p.lon, p.lat]),
    );
    const pos = positionAt(track.segments, shownT, track.interpolate);
    const last = lines.at(-1);
    if (pos && pos.fix === 'on' && last) last.push([pos.lon, pos.lat]);
    return {
      type: 'Feature',
      properties: {},
      geometry: {
        type: 'MultiLineString',
        coordinates: lines.filter((l) => l.length >= 2),
      },
    };
  }

  function drawPlayed(): void {
    if (!ready || !map || playedTimer !== null) return;
    const wait = PLAYED_EVERY_MS - (performance.now() - lastPlayedAt);
    const draw = () => {
      playedTimer = null;
      lastPlayedAt = performance.now();
      (map?.getSource('video-played') as GeoJSONSource | undefined)?.setData(
        playedData(),
      );
    };
    if (wait <= 0) draw();
    else playedTimer = setTimeout(draw, wait);
  }

  function drawRoute(): void {
    if (!ready || !map) return;
    const { ready: done, pending } = splitRoute(track.segments, readyS);
    const collection = (lines: number[][][]) => ({
      type: 'Feature' as const,
      properties: {},
      geometry: { type: 'MultiLineString' as const, coordinates: lines },
    });
    (map.getSource('video-route') as GeoJSONSource).setData(collection(done));
    (map.getSource('video-pending') as GeoJSONSource).setData(collection(pending));
  }

  function projectedPoints(): ProjectedPoint[] {
    projected ??= projectTrack(track.segments, (lat, lon) => {
      const p = map!.project([lon, lat]);
      return { x: p.x, y: p.y };
    });
    return projected;
  }

  function onkeydown(e: KeyboardEvent): void {
    if (e.altKey || e.ctrlKey || e.metaKey || flat.length === 0) return;
    const index = indexAtOrBefore(flat, shownT);
    const target = keyTarget(e.key, e.shiftKey, {
      index,
      between: index >= 0 && flat[index]!.t_s < shownT,
      count: flat.length,
    });
    if (target === null) return;
    // The marker lives in the map's canvas container, so without this the map would pan too.
    e.preventDefault();
    e.stopPropagation();
    const moment = clampSeek(flat[target]!.t_s, duration, readyS);
    place(moment);
    onseek(moment);
  }

  function dragStep(): void {
    if (!map || !marker) return;
    const at = map.project(marker.getLngLat());
    const raw = momentAt(projectedPoints(), at.x, at.y, track.interpolate);
    if (raw === null) return;
    const moment = clampSeek(raw, duration, readyS);
    place(moment);
    const now = performance.now();
    if (now - lastSeekAt >= SEEK_EVERY_MS) {
      lastSeekAt = now;
      onseek(moment);
    }
  }

  /** A click on the map takes the dot to the nearest spot of the route. */
  function onmapclick(e: {
    point: { x: number; y: number };
    originalEvent?: Event;
  }): void {
    const target = e.originalEvent?.target;
    if (
      !map ||
      dragging ||
      (target instanceof Node && marker?.getElement().contains(target))
    )
      return;
    const raw = momentAt(projectedPoints(), e.point.x, e.point.y, track.interpolate);
    if (raw === null) return;
    const moment = clampSeek(raw, duration, readyS);
    place(moment);
    onseek(moment);
  }

  function followMarker(): void {
    if (!follow || !map || !marker || dragging) return;
    const now = performance.now();
    const wait = FOLLOW_EVERY_MS - (now - lastFollowAt);
    if (wait > 0) {
      // A step that comes too soon is not lost: the last one is applied when the wait is over.
      followTimer ??= setTimeout(() => {
        followTimer = null;
        followMarker();
      }, wait);
      return;
    }
    const size = map.getContainer();
    const at = map.project(marker.getLngLat());
    const mx = (size.clientWidth * (1 - MIDDLE)) / 2;
    const my = (size.clientHeight * (1 - MIDDLE)) / 2;
    const inside =
      at.x >= mx &&
      at.x <= size.clientWidth - mx &&
      at.y >= my &&
      at.y <= size.clientHeight - my;
    if (inside) return;
    lastFollowAt = now;
    const center = marker.getLngLat();
    if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) {
      map.jumpTo({ center });
    } else {
      map.easeTo({ center, duration: 400 });
    }
  }

  function addLine(
    id: string,
    colourToken: string,
    width: number,
    opacity: number,
    dashed = false,
  ): void {
    map!.addSource(id, {
      type: 'geojson',
      data: {
        type: 'Feature',
        properties: {},
        geometry: { type: 'MultiLineString', coordinates: [] },
      },
    });
    map!.addLayer({
      id,
      type: 'line',
      source: id,
      layout: { 'line-join': 'round', 'line-cap': dashed ? 'butt' : 'round' },
      paint: {
        'line-color': tokenColour(colourToken),
        'line-width': width,
        'line-opacity': opacity,
        ...(dashed ? { 'line-dasharray': [1.5, 2] } : {}),
      },
    });
  }

  onMount(() => {
    const bbox = (track.bbox ?? [-180, -85, 180, 85]) as [number, number, number, number];
    map = createMap(container, meta, bbox, () => (noWebgl = true));
    const m = map;
    if (!m) return;
    m.on('click', onmapclick);
    m.on('moveend', () => (projected = null));
    m.on('resize', () => (projected = null));
    m.on('movestart', (e) => {
      // A move the person made carries the browser event; the map's own easing does not.
      if ((e as { originalEvent?: unknown }).originalEvent) follow = false;
    });
    m.on('load', () => {
      addLine('video-route', '--color-accent', 4, 0.55);
      addLine('video-pending', '--color-accent', 4, 0.55, true);
      addLine('video-played', '--color-accent', 5, 1);
      marker = new Marker({ element: markerElement(), draggable: true })
        .setLngLat([0, 0])
        .addTo(m);
      marker.on('dragstart', () => {
        dragging = true;
        lastSeekAt = Number.NEGATIVE_INFINITY;
        onscrubstart();
      });
      marker.on('drag', dragStep);
      marker.on('dragend', () => {
        dragging = false;
        onscrubend(shownT);
      });
      ready = true;
    });
    return () => {
      if (playedTimer !== null) clearTimeout(playedTimer);
      if (followTimer !== null) clearTimeout(followTimer);
      playedTimer = followTimer = null;
      marker?.getElement().removeEventListener('keydown', onkeydown);
      marker?.remove();
      marker = null;
      map?.remove();
      map = null;
      ready = false;
    };
  });

  $effect(() => {
    void track;
    void readyS;
    if (ready) untrack(drawRoute);
  });

  $effect(() => {
    void track;
    projected = null;
  });

  $effect(() => {
    const playhead = t;
    void ready;
    void track;
    void duration;
    if (ready && !dragging) untrack(() => place(playhead));
  });

  $effect(() => {
    if (follow) untrack(followMarker);
  });
</script>

{#if noWebgl}
  <p
    class="surface p-6 text-body text-warn-text"
    role="status"
    data-testid="map-webgl-unsupported"
  >
    The map needs WebGL2, which this browser could not start. The video still plays.
  </p>
{/if}
<div
  class="flex min-h-72 flex-1 flex-col gap-2 max-md:min-h-[18rem]"
  class:hidden={noWebgl}
  data-testid="video-route-map"
  data-thinned={track.thinned || undefined}
>
  <div
    bind:this={container}
    class="min-h-64 w-full flex-1 rounded-card border border-line"
    role="application"
    aria-label="Map of the route"
  ></div>
  <div class="flex items-center justify-between gap-3">
    <p
      class="min-h-5 text-meta text-fg-2"
      role="status"
      aria-live="polite"
      data-testid="route-gap-note"
    >
      {fix === 'none' ? track.gap_note : ''}
    </p>
    <Button
      size="sm"
      icon="follow"
      class="touch:min-h-11 {follow
        ? 'border-accent-line bg-accent-soft text-accent-text'
        : ''}"
      aria-pressed={follow}
      title="Keep the dot in view while the video plays"
      data-testid="route-follow"
      onclick={() => (follow = !follow)}
    >
      Follow the video
    </Button>
  </div>
</div>

<style>
  /* axe link-in-text-block: MapLibre's attribution links are only distinguishable by colour. */
  :global(.maplibregl-ctrl-attrib a) {
    text-decoration: underline;
  }
</style>
