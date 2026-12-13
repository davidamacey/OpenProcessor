<script lang="ts" module>
  import type { PhotoRect, Viewport } from '$lib/library/zoomPan';

  /** What the overlay snippet is given. */
  export interface StageOverlay {
    /** The whole photo's rectangle in the stage, in CSS pixels. */
    rect: PhotoRect;
    viewport: Viewport;
    /** CSS pixels per pixel of the photo's file. */
    scale: number;
  }
</script>

<script lang="ts">
  /**
   * One photo on a deep-zoom stage (OpenSeadragon 6.1.1, BSD-3-Clause). The photo is a picture
   * pyramid: the served `levels` (the preview, then the editor's whole-frame cuts), smallest first,
   * which OpenSeadragon's `legacy-image-pyramid` source draws from the sharpest level the zoom
   * needs. A single `imageUrl` (the edited version of a photo) is drawn as one picture.
   *
   * The stage is the home of every zoom: the maths is `$lib/library/zoomPan`, the stage turns it
   * into OpenSeadragon calls and reports the viewport back, so the viewer, the compare panes and
   * their sync all speak one normalized viewport. The `overlay` snippet receives the photo's
   * rectangle on screen; a layer drawn in photo coordinates (the faces, the text, the privacy
   * cover, the focus overlay) is mounted in it and follows every zoom and pan.
   *
   * The stage handles pointer and touch (drag, wheel, pinch, double click); the keys are the
   * caller's. OpenSeadragon is loaded when a stage opens, so the library's other pages do not pay
   * for it.
   */
  import { onMount, type Snippet } from 'svelte';
  import type { Viewer } from 'openseadragon';
  import type { ImageLevel } from '$contracts/ts/libraryWire';
  import {
    FIT,
    MAX_DEVICE_ZOOM,
    clampViewport,
    focusViewport,
    osdZoom,
    photoRect,
    scaleOf,
    scaleOfOsdZoom,
    toViewport,
    trueSizeAt,
    zoomedBy,
    type NormBox,
  } from '$lib/library/zoomPan';

  interface Props {
    /** The picture pyramid, smallest first. Ignored when `imageUrl` is set. */
    levels?: ImageLevel[];
    /** One picture instead of the pyramid; its size is read from the file. */
    imageUrl?: string;
    /** The photo's own size in pixels (the true size the zoom is measured against). */
    width: number;
    height: number;
    label: string;
    /** The first tile of the picture is in. */
    onload?: () => void;
    /** A tile or the picture did not load; `url` is the file that failed. */
    onerror?: (url: string) => void;
    /** The viewport changed (by the person or by a call); `scale` is CSS pixels per photo pixel. */
    onviewport?: (viewport: Viewport, scale: number) => void;
    /** The person moved the picture (drag, wheel, pinch, double click), as against a call. */
    ongesture?: () => void;
    overlay?: Snippet<[StageOverlay]>;
  }
  let {
    levels = [],
    imageUrl,
    width,
    height,
    label,
    onload,
    onerror,
    onviewport,
    ongesture,
    overlay,
  }: Props = $props();

  let host = $state<HTMLDivElement>();
  let stageW = $state(0);
  let stageH = $state(0);
  let viewport = $state<Viewport>(FIT);
  let loaded = $state(false);
  let failed = false;
  let osd: typeof import('openseadragon') | null = null;
  let viewer: Viewer | null = null;
  // Calls made through `show` and `focus` move the viewer at once and are not echoed to `onviewport`.
  let quiet = 0;

  const GESTURES = [
    'canvas-drag',
    'canvas-scroll',
    'canvas-pinch',
    'canvas-double-click',
  ] as const;

  const photo = $derived({ width, height });
  const stage = $derived({ width: stageW, height: stageH });
  const scale = $derived(scaleOf(viewport, photo, stage));
  const rect = $derived(photoRect(viewport, photo, stage));
  const dpr = () => (typeof window === 'undefined' ? 1 : window.devicePixelRatio || 1);

  function read(): Viewport {
    if (!viewer) return FIT;
    const centre = viewer.viewport.getCenter(true);
    const zoom = viewer.viewport.getZoom(true);
    return toViewport(
      centre.x,
      (centre.y * photo.width) / photo.height,
      scaleOfOsdZoom(zoom, photo, stage),
      photo,
      stage,
    );
  }

  function refresh(): void {
    if (!viewer || stageW <= 0) return;
    viewport = read();
    if (quiet === 0) onviewport?.(viewport, scaleOf(viewport, photo, stage));
  }

  function apply(target: Viewport, immediately: boolean): void {
    if (!viewer || !osd || stageW <= 0) return;
    const to = clampViewport(target, photo, stage, dpr());
    const zoom = osdZoom(scaleOf(to, photo, stage), photo, stage);
    viewer.viewport.zoomTo(zoom, undefined, immediately);
    viewer.viewport.panTo(
      new osd.Point(to.cx, (to.cy * photo.height) / photo.width),
      immediately,
    );
    if (immediately) refresh();
  }

  function silently(run: () => void): void {
    quiet += 1;
    try {
      run();
    } finally {
      quiet -= 1;
    }
  }

  /** The viewport on screen now. */
  export function current(): Viewport {
    return viewport;
  }
  /** The whole photo in the stage. */
  export function fit(): void {
    apply(FIT, false);
  }
  /** Zooms about the stage's centre by `factor` (above 1 zooms in). */
  export function zoomBy(factor: number): void {
    apply(zoomedBy(viewport, factor, photo, stage, dpr()), false);
  }
  /** True size (one photo pixel per device pixel) about the stage's centre. */
  export function trueSize(): void {
    apply(trueSizeAt(viewport.cx, viewport.cy, photo, stage, dpr()), false);
  }
  /** True size centred on a box of the photo (a face, the subject). */
  export function focus(box: NormBox): void {
    apply(focusViewport(box, photo, stage, dpr()), false);
  }
  /** Shows a viewport at once and without telling `onviewport` (a pane following another). */
  export function show(target: Viewport): void {
    silently(() => apply(target, true));
  }
  /** Shows true size on a box at once and without telling `onviewport`. */
  export function showFocus(box: NormBox): void {
    silently(() => apply(focusViewport(box, photo, stage, dpr()), true));
  }
  /** The zoom limits are the stage's: whether the viewport is already at fit. */
  export function atFit(): boolean {
    return viewport.rel <= 1 + 1e-6;
  }
  /** Whether the viewport is already at the largest zoom. */
  export function atMost(): boolean {
    return scale >= MAX_DEVICE_ZOOM / dpr() - 1e-6;
  }

  onMount(() => {
    let gone = false;
    void (async () => {
      const module = await import('openseadragon');
      if (gone || !host) return;
      osd = module.default;
      const top = levels.at(-1);
      viewer = osd({
        element: host,
        tileSources: imageUrl
          ? { type: 'image', url: imageUrl }
          : { type: 'legacy-image-pyramid', levels: levels.map((l) => ({ ...l })) },
        showNavigationControl: false,
        keyboardNavEnabled: false,
        homeFillsViewer: false,
        constrainDuringPan: true,
        visibilityRatio: 1,
        minZoomImageRatio: 1,
        maxZoomPixelRatio: MAX_DEVICE_ZOOM * Math.max(1, top ? width / top.width : 1),
        gestureSettingsMouse: {
          clickToZoom: false,
          dblClickToZoom: true,
          scrollToZoom: true,
        },
        animationTime: 0.6,
        blendTime: 0.15,
        crossOriginPolicy: false,
      });
      viewer.addHandler('animation', refresh);
      viewer.addHandler('animation-finish', refresh);
      viewer.addHandler('resize', refresh);
      viewer.addHandler('open', refresh);
      for (const gesture of GESTURES) {
        viewer.addHandler(gesture, () => ongesture?.());
      }
      viewer.addHandler('tile-loaded', () => {
        if (loaded) return;
        loaded = true;
        onload?.();
      });
      viewer.addHandler('tile-load-failed', (e) => {
        if (failed) return;
        failed = true;
        onerror?.(e.tile?.url ?? '');
      });
      viewer.addHandler('open-failed', (e) => {
        if (failed) return;
        failed = true;
        onerror?.(typeof e.source === 'string' ? e.source : (imageUrl ?? ''));
      });
    })();
    return () => {
      gone = true;
      viewer?.destroy();
      viewer = null;
    };
  });
</script>

<div class="relative size-full overflow-hidden bg-surface-2">
  <div
    bind:this={host}
    bind:clientWidth={stageW}
    bind:clientHeight={stageH}
    class="absolute inset-0"
    role="img"
    aria-label={label}
    data-testid="viewer-image"
    data-loaded={loaded}
    data-src={imageUrl ?? levels[0]?.url ?? ''}
  ></div>
  {#if overlay && stageW > 0}
    <div
      class="pointer-events-none absolute"
      style:left="{rect.left}px"
      style:top="{rect.top}px"
      style:width="{rect.width}px"
      style:height="{rect.height}px"
      data-testid="stage-overlay"
    >
      {@render overlay({ rect, viewport, scale })}
    </div>
  {/if}
</div>
