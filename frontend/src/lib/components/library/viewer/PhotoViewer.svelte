<script lang="ts">
  /**
   * The photo viewer: one photo full screen over the library, its place in the served context
   * ("12 of 412"), a filmstrip of the photos around it and the acts of the photo (favourite,
   * pick, reject, trash, faces, zoom). The arrows and `[` `]` step through the context; Escape
   * closes. The info panel is the caller's `info` snippet: a column beside the picture, or
   * a panel over it at 430 px. Mount point `viewer.banner` draws above the picture. A video opens
   * in its pane (the player, its analysis, moments and people) in place of the picture; the zoom,
   * face and text acts belong to a flat picture and are not offered for it.
   *
   * A flat picture is a deep-zoom stage (`ViewerPicture`): the toolbar zooms it (out, in, Fit, and
   * 100%, which is one photo pixel per screen pixel), and the focus key zooms to the next served
   * target, the sharpest face first and then the subject. The bar is `ViewerToolbar`.
   */
  import { onMount, tick, type Snippet } from 'svelte';
  import { MediaQuery } from 'svelte/reactivity';
  import { page } from '$app/state';
  import { displayPath } from '$components/library/bundles/bundleView';
  import FocusReadout from '$components/library/viewer/FocusReadout.svelte';
  import DrawFaceDialog from '$components/library/viewer/DrawFaceDialog.svelte';
  import DrawPlateDialog from '$components/library/viewer/DrawPlateDialog.svelte';
  import type { Box } from '$components/library/viewer/drawBox';
  import VideoPane from '$components/library/video/VideoPane.svelte';
  import LookUpPanel from '$components/library/viewer/LookUpPanel.svelte';
  import PanoramaView from '$components/library/viewer/PanoramaView.svelte';
  import ViewerPicture from '$components/library/viewer/ViewerPicture.svelte';
  import ViewerToolbar, {
    type ZoomAct,
  } from '$components/library/viewer/ViewerToolbar.svelte';
  import FilmstripSkeleton from '$components/library/viewer/FilmstripSkeleton.svelte';
  import Filmstrip from '$components/Filmstrip.svelte';
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import Drawer from '$components/ui/Drawer.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import type { MenuItem } from '$components/ui/Menu.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { resolveApiUrl } from '$lib/api';
  import { getLibrarySettings } from '$lib/api_librarySettings';
  import { ACT_LABELS } from '$lib/library/bulkActions';
  import { reachForCount, stripPadding } from '$lib/library/filmstripWindow';
  import { preloadPictures } from '$lib/library/preloadPictures';
  import { isVideoDetail, mediaNoun } from '$lib/library/mediaKind';
  import { PictureLoad } from '$lib/library/pictureLoad.svelte';
  import { FocusOverlayState } from '$lib/library/focusOverlay.svelte';
  import { hasReadings } from '$lib/library/plateView';
  import { plateTextWords } from '$lib/plateText/wordsStore.svelte';
  import { plateReadings } from '$lib/library/plateReadings.svelte';
  import type { PhotoViewerState } from '$lib/library/photoViewerState.svelte';
  import { SLOTS } from '$lib/library/slots';
  import { contextOf, openAt, viewerBackWords } from '$lib/library/viewerContext';
  import { viewBeacon } from '$lib/library/viewBeacon';
  import {
    MAX_DEVICE_ZOOM,
    nextTarget,
    percentOfTrueSize,
    type NormBox,
    type Viewport,
  } from '$lib/library/zoomPan';
  import { keymapStore } from '$stores/keymap.svelte';
  import { libraryHistory } from '$stores/libraryHistory.svelte';
  import { toastStore } from '$stores/toast.svelte';

  interface Props {
    viewer: PhotoViewerState;
    onclose: () => void;
    /** Opens the photo with this id (the neighbours, a filmstrip tile). */
    onstep: (imageId: string) => void;
    /** An act of the photo: its id is the library act's (`favourite`, `trash`, ...). */
    onact: (id: 'favourite' | 'pick' | 'reject' | 'unflag' | 'lock' | 'trash') => void;
    /** An act is running: the buttons wait. */
    busy: string | null;
    onretry: () => void;
    /** The info panel; the viewer shows its button only when there is one. */
    info?: Snippet;
  }
  let { viewer, onclose, onstep, onact, busy, onretry, info }: Props = $props();

  /** One press of Zoom in or out, and of `+` and `-`. */
  const ZOOM_STEP = 1.5;
  let picture: ViewerPicture | undefined = $state();
  // What the stage last said about the zoom: the percent of true size and whether either end is reached.
  let zoom = $state<{ percent: number | null; atFit: boolean; atMost: boolean }>({
    percent: null,
    atFit: true,
    atMost: false,
  });
  // The target the focus key last went to (-1: none yet) and whether its label is shown.
  let focusAt = $state(-1);
  let focusShown = $state(false);
  let showFaces = $state(false);
  let showText = $state(false);
  let showPlates = $state(false);
  // Where the photo is sharp: the served grid, read the first time the overlay is turned on.
  const focusOverlay = new FocusOverlayState();
  // Drawing a face: the layer while the box is drawn, then the box waiting for a person.
  let drawing = $state(false);
  let drawn = $state<Box | null>(null);
  // Drawing a plate: the same layer, started from the info panel's "Add a plate" (the store's
  // `drawing`), then the box waiting for the text.
  let drawnPlate = $state<Box | null>(null);
  const plateSubject = $derived({
    noun: 'plate',
    confirm: plateTextWords.control('add_plate').label,
    icon: 'car' as const,
  });
  const narrow = new MediaQuery('max-width: 767px');
  // A 384 px information column beside the photo leaves a tablet window half a photo, so it
  // sits beside the photo only from 1024 px; below that it opens as a drawer over it.
  const infoBeside = new MediaQuery('min-width: 1024px');

  /** Ends the drawing (cancelled, or the face saved). The layer and its "Name this face" button
   *  are gone, so focus goes to what began the drawing: the toolbar's "Add a face", or the More
   *  menu that holds it on a phone. */
  async function stopDrawing(): Promise<void> {
    drawing = false;
    drawn = null;
    await tick();
    const opener = narrow.current ? 'viewer-more' : 'viewer-draw-face';
    document.querySelector<HTMLElement>(`[data-testid="${opener}"]`)?.focus();
  }
  // The look-up button is the library's to offer: it is absent until the settings say so.
  let lookupAvailable = $state(false);
  let lookingUp = $state(false);
  onMount(() => {
    const ctrl = new AbortController();
    getLibrarySettings(ctrl.signal).then(
      (s) => (lookupAvailable = s.lookup_available),
      () => {},
    );
    return () => ctrl.abort();
  });

  /** Closes the look-up panel; focus goes back to what opened it: the toolbar's button, or the
   *  More menu that holds it on a phone. */
  async function stopLookUp(): Promise<void> {
    lookingUp = false;
    await tick();
    const opener = narrow.current ? 'viewer-more' : 'viewer-lookup';
    document.querySelector<HTMLElement>(`[data-testid="${opener}"]`)?.focus();
  }
  /** Escape closes the topmost layer: the look-up pane beside the photo first, whatever has focus
   *  (the pane's own Escape only sees the key while it holds focus), then the viewer. */
  function escapeLayer(): void {
    if (lookingUp && infoBeside.current) void stopLookUp();
    else onclose();
  }
  let infoOpen = $state<boolean | null>(null);
  const infoShown = $derived(infoOpen ?? infoBeside.current);

  let loaded = $state(false);
  // A 360 photo opens as a sphere; one the viewer cannot load as a sphere is shown flat.
  let panoramaFailed = $state(false);
  const pictureLoad = new PictureLoad();
  // The edited version shows first; the choice is this photo's and is not stored.
  let showOriginal = $state(false);

  const detail = $derived(viewer.detail);
  // The photo asked for. A flag changed on it (Favourite) hands the viewer a new detail of the
  // same photo: the view below starts again only when this id changes, never for a new object.
  const openedId = $derived(detail?.image_id ?? '');
  // The photo is drawn as a sphere: it turns by dragging, so the zoom, the faces and the text
  // layers have nothing to act on. The flat fallback (the sphere failed) shows them again.
  const sphere = $derived(
    viewer.status === 'ready' && !!detail?.panorama && !panoramaFailed,
  );
  // A video is shown by its pane; what the zoom, the faces and the text act on is a flat picture.
  const video = $derived(viewer.status === 'ready' && !!detail && isVideoDetail(detail));
  // Beside the picture. A video has its text below it over the whole width, so where no margin is left for
  // the arrows they stand in the bottom corners, which the video pane keeps free.
  const arrowsAt = $derived(
    `top-1/2 -translate-y-1/2 ${video ? '@max-5xl:top-auto @max-5xl:bottom-3 @max-5xl:translate-y-0' : ''}`,
  );
  const flat = $derived(!sphere && !video);
  // The word for the opened item; "photo" until the detail says what it is.
  const noun = $derived(detail ? mediaNoun(detail) : 'photo');
  const infoLabel = $derived(`${noun === 'video' ? 'Video' : 'Photo'} information`);
  // The words of the search the video was opened from: its moments are listed and opened at.
  const searchWords = $derived(
    page.url.searchParams.get('context') === 'search'
      ? page.url.searchParams.get('q')
      : null,
  );
  const startAt = $derived(openAt(page.url));
  const pictureUrl = $derived(
    detail ? resolveApiUrl(displayPath(detail, showOriginal)) : '',
  );
  const name = $derived(detail?.title || detail?.file_name || 'Photo');
  const targets = $derived(detail?.focus ?? []);

  // A new photo starts at fit; its faces are asked for again.
  $effect(() => {
    const opened = openedId;
    const leave = opened ? viewBeacon.noteAfterDwell(opened) : undefined;
    zoom = { percent: null, atFit: true, atMost: false };
    focusAt = -1;
    focusShown = false;
    focusOverlay.reset();
    showFaces = false;
    showText = false;
    // A list narrowed by a plate text opens each photo at its plates.
    showPlates = platesInContext;
    drawing = false;
    drawn = null;
    plateReadings.drawing = false;
    drawnPlate = null;
    lookingUp = false;
    showOriginal = false;
    loaded = false;
    panoramaFailed = false;
    pictureLoad.reset();
    // Leaving before the dwell is over drops the view: a plain load writes nothing.
    return leave;
  });
  // The other version of the photo is another picture: a failure of the first is not its.
  $effect(() => {
    void showOriginal;
    pictureLoad.reset();
    loaded = false;
  });

  // The photos beside this one are loaded once its own picture is in, so a step shows its picture at
  // once without the two ever competing for the connection.
  $effect(() => {
    if (loaded) preloadPictures(viewer.preloadUrls.map(resolveApiUrl));
  });

  // Why the acts that need a photo are off: it is still loading, or it could not be read.
  const noPhoto = $derived(
    detail
      ? undefined
      : viewer.status === 'failed'
        ? 'The photo did not load, so there is nothing to act on'
        : 'Available once the photo has loaded',
  );
  const faceCount = $derived(detail?.faces.length ?? 0);
  const hasText = $derived(detail?.has_text_lines ?? false);
  // The plates toggle is offered only for a photo the plate pass read plates in.
  const hasPlates = $derived(!!detail && hasReadings(detail.plate_text));
  const platesInContext = $derived(!!contextOf(page.url).filter.plate_text);
  $effect(() => {
    if (showPlates && hasPlates && openedId) void plateReadings.ensure(openedId);
  });
  const glyph = (id: string) => keymapStore.glyph(id);

  function onzoomed(viewport: Viewport, scale: number): void {
    const dpr = window.devicePixelRatio || 1;
    zoom = {
      percent: percentOfTrueSize(scale, dpr),
      atFit: viewport.rel <= 1.001,
      atMost: scale >= MAX_DEVICE_ZOOM / dpr - 1e-6,
    };
  }

  /** The whole photo in view. */
  export function fit(): void {
    focusAt = -1;
    focusShown = false;
    picture?.fit();
  }
  /** Zooms to the next served target at true size: the sharpest face first, then the subject. */
  export function focusNext(): void {
    if (!flat || targets.length === 0) return;
    focusAt = nextTarget(focusAt, targets.length);
    focusShown = true;
    picture?.focus(targets[focusAt]!.box as unknown as NormBox);
  }
  function zoomed(act: ZoomAct): void {
    if (act === 'in') picture?.zoomBy(ZOOM_STEP);
    else if (act === 'out') picture?.zoomBy(1 / ZOOM_STEP);
    else if (act === 'true') {
      focusShown = false;
      picture?.trueSize();
    } else if (act === 'fit') fit();
    else focusNext();
  }

  /** Turns the focus overlay on or off (the key `o`). */
  export async function toggleFocusOverlay(): Promise<void> {
    if (!flat || !detail) return;
    if (focusOverlay.status !== 'absent') await focusOverlay.toggle(detail.image_id);
    // No grid yet, or the read failed: say so in the server's words, never nothing.
    if (focusOverlay.error) toastStore.error(focusOverlay.error);
  }

  function toggled(
    what: 'faces' | 'plates' | 'text' | 'draw' | 'lookup' | 'info' | 'overlay',
  ): void {
    if (what === 'overlay') void toggleFocusOverlay();
    else if (what === 'faces') showFaces = !showFaces;
    else if (what === 'plates') showPlates = !showPlates;
    else if (what === 'text') showText = !showText;
    else if (what === 'draw') drawing = !drawing;
    else if (what === 'lookup') lookingUp = true;
    else infoOpen = !infoShown;
  }

  const more = $derived<MenuItem[]>([
    {
      id: 'history',
      label: 'History',
      icon: 'history',
      onselect: () => libraryHistory.show(),
    },
    {
      id: 'pick',
      label: 'Mark as pick',
      icon: 'pick',
      disabled: busy !== null,
      onselect: () => onact('pick'),
    },
    {
      id: 'reject',
      label: 'Mark as reject',
      icon: 'ban',
      disabled: busy !== null,
      onselect: () => onact('reject'),
    },
    {
      id: 'unflag',
      label: 'Clear pick or reject',
      icon: 'x',
      disabled: busy !== null,
      onselect: () => onact('unflag'),
    },
    // The look-up, face and zoom buttons of the toolbar are hidden below md: the menu holds
    // them. The text button stays in the bar, where a phone's person finds it. The look-up asks
    // about the whole picture, so a sphere has it; the rest act on a flat one.
    ...(narrow.current && lookupAvailable && !video
      ? [
          {
            id: 'look-up',
            label: 'What is this?',
            icon: 'look-up' as const,
            onselect: () => (lookingUp = true),
          },
        ]
      : []),
    ...(narrow.current && flat
      ? [
          {
            id: 'draw-face',
            label: 'Add a face',
            icon: 'square-dashed' as const,
            onselect: () => (drawing = true),
          },
        ]
      : []),
    ...(narrow.current && flat
      ? [
          {
            id: 'zoom-in',
            label: 'Zoom in',
            icon: 'zoom-in' as const,
            disabled: zoom.atMost,
            onselect: () => zoomed('in'),
          },
          {
            id: 'zoom-out',
            label: 'Zoom out',
            icon: 'zoom-out' as const,
            disabled: zoom.atFit,
            onselect: () => zoomed('out'),
          },
          {
            id: 'zoom-fit',
            label: 'Fit',
            icon: 'maximize' as const,
            disabled: zoom.atFit,
            onselect: () => zoomed('fit'),
          },
          {
            id: 'zoom-true',
            label: '100%',
            icon: 'zoom-in' as const,
            onselect: () => zoomed('true'),
          },
        ]
      : []),
    {
      id: 'lock',
      label: ACT_LABELS.lock,
      icon: 'lock',
      disabled: busy !== null,
      testid: 'viewer-lock',
      onselect: () => onact('lock'),
    },
    {
      id: 'trash',
      label: ACT_LABELS.trash,
      icon: 'trash',
      tone: 'danger',
      disabled: busy !== null,
      onselect: () => onact('trash'),
    },
  ]);

  // Empty slots at an end of the list keep the open photo in the middle of the strip.
  const pad = $derived.by(() => {
    const here = viewer.strip.findIndex((t) => t.id === viewer.activeId);
    if (here < 0) return { start: 0, end: 0 };
    return stripPadding(here, viewer.strip.length - 1 - here, viewer.reach);
  });

  // A strip tile is named by its place in the context: "Open photo 5 of 1,204".
  function stripLabel(i: number): string {
    const at = viewer.position;
    const here = viewer.strip.findIndex((t) => t.id === viewer.activeId);
    if (at === null || viewer.total === null || here < 0) return 'Open photo';
    const total = viewer.totalCapped
      ? `${viewer.total.toLocaleString()}+`
      : viewer.total.toLocaleString();
    return `Open photo ${(at + i - here + 1).toLocaleString()} of ${total}`;
  }

  const position = $derived(
    viewer.position !== null && viewer.total !== null
      ? `${viewer.position + 1} of ${
          viewer.totalCapped
            ? `${viewer.total.toLocaleString()}+`
            : viewer.total.toLocaleString()
        }`
      : null,
  );

  function onkeydown(e: KeyboardEvent): void {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const t = e.target;
    if (t instanceof HTMLElement && /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName)) return;
    if (document.querySelector('[role=dialog][data-dialog=edit]')) return;
    if (!flat) return;
    if (e.key === '+' || e.key === '=') zoomed('in');
    else if (e.key === '-') zoomed('out');
    else return;
    e.preventDefault();
  }

  const plateBoxes = $derived(
    showPlates && hasPlates && plateReadings.imageId === openedId
      ? plateReadings.readings
      : null,
  );
</script>

<svelte:window {onkeydown} />

<Modal
  label="Photo viewer"
  onclose={escapeLayer}
  layer="drawer"
  align="start"
  scrim="bg-surface-0"
  panelClass="flex h-full w-full flex-col bg-surface-0"
  data-testid="photo-viewer"
>
  <ViewerToolbar
    {detail}
    {name}
    backLabel={viewerBackWords(contextOf(page.url))}
    {position}
    {flat}
    {video}
    {noun}
    {noPhoto}
    {busy}
    zoomPercent={zoom.percent}
    atFit={zoom.atFit}
    atMost={zoom.atMost}
    focusCount={targets.length}
    {faceCount}
    {hasPlates}
    {hasText}
    {lookupAvailable}
    hasInfo={!!info}
    {infoShown}
    {showFaces}
    {showPlates}
    {showText}
    showOverlay={focusOverlay.shown}
    overlayLoading={focusOverlay.status === 'loading'}
    overlayWhy={focusOverlay.status === 'absent'
      ? (focusOverlay.error ?? undefined)
      : undefined}
    {drawing}
    {lookingUp}
    {more}
    {onclose}
    onact={() => onact('favourite')}
    onzoom={zoomed}
    ontoggle={toggled}
  />

  {#each SLOTS['viewer.banner'] as Banner, i (i)}
    {#if detail}<Banner photo={detail} />{/if}
  {/each}

  <div class="flex min-h-0 flex-1">
    <div class="flex min-h-0 min-w-0 flex-1 flex-col">
      <div class="@container relative min-h-0 flex-1">
        <div class="absolute inset-0 overflow-auto" data-testid="viewer-stage">
          {#if viewer.status === 'failed'}
            <div
              class="flex size-full min-h-full items-center justify-center p-6 max-md:px-14"
              data-testid="viewer-failed"
            >
              <div class="w-full max-w-lg">
                <ErrorState
                  title="This photo did not load"
                  error={viewer.error}
                  {onretry}
                />
              </div>
            </div>
          {:else if viewer.status === 'loading' || !detail}
            <div
              class="flex size-full items-center justify-center p-4"
              data-testid="viewer-loading"
            >
              <Skeleton block class="aspect-[3/2] w-full max-w-3xl" />
            </div>
          {:else if video}
            {#key detail.image_id}
              <VideoPane imageId={detail.image_id} q={searchWords} at={startAt} />
            {/key}
          {:else if detail.panorama && !panoramaFailed}
            {#key detail.image_id}
              <div
                class="absolute inset-0 bg-surface-2"
                data-testid="viewer-panorama-stage"
              >
                <PanoramaView url={pictureUrl} onerror={() => (panoramaFailed = true)} />
              </div>
            {/key}
          {:else}
            <div class="absolute inset-0">
              {#key detail.image_id}
                <ViewerPicture
                  bind:this={picture}
                  {detail}
                  {name}
                  picture={pictureLoad}
                  {showOriginal}
                  {showFaces}
                  {showText}
                  focusMap={focusOverlay.shown ? focusOverlay.map : null}
                  plates={plateBoxes}
                  drawingFace={drawing}
                  drawingPlate={plateReadings.drawing}
                  {plateSubject}
                  onloaded={() => (loaded = true)}
                  ontoggleoriginal={() => (showOriginal = !showOriginal)}
                  onviewport={onzoomed}
                  ongesture={() => (focusShown = false)}
                  onfaceconfirm={(box) => (drawn = box)}
                  onfacecancel={() => void stopDrawing()}
                  onplateconfirm={(box) => (drawnPlate = box)}
                  onplatecancel={() => (plateReadings.drawing = false)}
                />
              {/key}
              {#if focusOverlay.shown && focusOverlay.map}
                <FocusReadout map={focusOverlay.map} />
              {/if}
              {#if focusShown && targets[focusAt]}
                <p
                  class="absolute bottom-3 left-3 rounded-chip bg-surface-3 px-2 py-1 text-meta text-fg-1"
                  role="status"
                  data-testid="viewer-focus-label"
                >
                  {targets[focusAt]!.label}
                </p>
              {/if}
            </div>
          {/if}
        </div>
        <Button
          variant="secondary"
          icon="chevron-left"
          aria-label="Previous photo"
          title="Previous photo ({glyph('library.move_left')} or {glyph(
            'library.viewer_previous',
          )})"
          class="absolute left-2 {arrowsAt} touch:min-h-11 touch:min-w-11"
          disabled={!viewer.previousId}
          disabledReason="This is the first photo."
          data-testid="viewer-previous"
          onclick={() => viewer.previousId && onstep(viewer.previousId)}
        />
        <Button
          variant="secondary"
          icon="chevron-right"
          aria-label="Next photo"
          title="Next photo ({glyph('library.move_right')} or {glyph(
            'library.viewer_next',
          )})"
          class="absolute right-2 {arrowsAt} touch:min-h-11 touch:min-w-11"
          disabled={!viewer.nextId}
          disabledReason="This is the last photo."
          data-testid="viewer-next"
          onclick={() => viewer.nextId && onstep(viewer.nextId)}
        />
      </div>
      {#if viewer.contextFailed}
        <p
          class="border-t border-line bg-warn-soft px-3 py-1.5 text-meta text-warn-text"
          role="status"
          data-testid="viewer-context-failed"
        >
          The photos around this one could not be read, so the arrows are off. Reload the
          page to try again.
        </p>
      {/if}
      {#if !detail && viewer.status === 'loading' && viewer.strip.length <= 1}
        <div class="shrink-0 border-t border-line bg-surface-1 px-3 py-2">
          <FilmstripSkeleton />
        </div>
      {/if}
      {#if viewer.strip.length > 1}
        <div class="shrink-0 border-t border-line bg-surface-1 px-3 py-2">
          <Filmstrip
            tiles={viewer.strip.map((t, i) => ({
              id: t.id,
              label: stripLabel(i),
              thumbUrl: t.thumbUrl && resolveApiUrl(t.thumbUrl),
              redact: t.redact.redact,
              redactPending: t.redact.redact_pending,
            }))}
            focusedId={viewer.activeId || null}
            navLabel="Photos around this one"
            onSelect={onstep}
            onfit={(count) => viewer.setReach(reachForCount(count))}
            padStart={pad.start}
            padEnd={pad.end}
          />
        </div>
      {/if}
    </div>
    {#if info && infoShown && infoBeside.current}
      <aside
        class="w-96 shrink-0 overflow-y-auto border-l border-line bg-surface-1"
        aria-label={infoLabel}
        data-testid="viewer-info"
      >
        {@render info()}
      </aside>
    {/if}
    {#if lookingUp && detail && infoBeside.current}
      <LookUpPanel imageId={detail.image_id} beside onclose={() => void stopLookUp()} />
    {/if}
  </div>
</Modal>

{#if drawn && detail}
  <DrawFaceDialog
    imageId={detail.image_id}
    box={drawn}
    onclose={() => {
      drawn = null;
      // Closed without saving: back to the box, whose "Name this face" button the dialog's
      // own focus return finds. After a save the drawing is over.
      if (!drawing) void stopDrawing();
    }}
    onsaved={async () => {
      drawing = false;
      // Reading the detail again resets the view; the faces are shown once it has the new one.
      await viewer.refresh();
      showFaces = true;
    }}
  />
{/if}

{#if drawnPlate && detail}
  <DrawPlateDialog
    imageId={detail.image_id}
    box={drawnPlate}
    onclose={() => (drawnPlate = null)}
    onsaved={async () => {
      plateReadings.drawing = false;
      drawnPlate = null;
      // The photo's plate row changes (a first plate), so the detail is read again.
      await viewer.refresh();
      showPlates = true;
    }}
  />
{/if}

{#if lookingUp && detail && !infoBeside.current}
  <LookUpPanel imageId={detail.image_id} onclose={() => void stopLookUp()} />
{/if}

{#if info && infoShown && !infoBeside.current}
  <Drawer
    label={infoLabel}
    side="right"
    widthClass="w-full"
    onclose={() => (infoOpen = false)}
  >
    <div data-testid="viewer-info">
      {@render info()}
    </div>
  </Drawer>
{/if}
