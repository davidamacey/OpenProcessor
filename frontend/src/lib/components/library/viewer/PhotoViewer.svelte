<script lang="ts">
  /**
   * The photo viewer: one photo full screen over the library, its place in the served context
   * ("12 of 412"), a filmstrip of the photos around it and the acts of the photo (favourite,
   * pick, reject, trash, faces, zoom). The arrows and `[` `]` step through the context; Escape
   * closes. The pictures are the served preview; the placeholder is the grey of the box until
   * it arrives. The info panel is the caller's `info` snippet: a column beside the picture, or
   * a panel over it at 430 px. Mount point `viewer.banner` draws above the picture. A video opens
   * in its pane (the player, its analysis, moments and people) in place of the picture; the zoom,
   * face and text acts belong to a flat picture and are not offered for it.
   */
  import { onMount, tick, type Snippet } from 'svelte';
  import { MediaQuery } from 'svelte/reactivity';
  import { page } from '$app/state';
  import { displayPath } from '$components/library/bundles/bundleView';
  import MotionPlayer from '$components/library/bundles/MotionPlayer.svelte';
  import VersionToggle from '$components/library/bundles/VersionToggle.svelte';
  import FaceBoxes from '$components/library/viewer/FaceBoxes.svelte';
  import DrawFace from '$components/library/viewer/DrawFace.svelte';
  import DrawFaceDialog from '$components/library/viewer/DrawFaceDialog.svelte';
  import DrawPlateDialog from '$components/library/viewer/DrawPlateDialog.svelte';
  import type { Box } from '$components/library/viewer/drawBox';
  import VideoPane from '$components/library/video/VideoPane.svelte';
  import LookUpPanel from '$components/library/viewer/LookUpPanel.svelte';
  import PanoramaView from '$components/library/viewer/PanoramaView.svelte';
  import PlateBoxes from '$components/library/plates/PlateBoxes.svelte';
  import TextLayer from '$components/library/viewer/TextLayer.svelte';
  import FilmstripSkeleton from '$components/library/viewer/FilmstripSkeleton.svelte';
  import Filmstrip from '$components/Filmstrip.svelte';
  import Modal from '$components/Modal.svelte';
  import BackButton from '$components/ui/BackButton.svelte';
  import Button from '$components/ui/Button.svelte';
  import Drawer from '$components/ui/Drawer.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Menu, { type MenuItem } from '$components/ui/Menu.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { resolveApiUrl } from '$lib/api';
  import { getLibrarySettings } from '$lib/api_librarySettings';
  import { plural } from '$lib/format/plural';
  import { ACT_LABELS } from '$lib/library/bulkActions';
  import { reachForCount, stripPadding } from '$lib/library/filmstripWindow';
  import { preloadPictures } from '$lib/library/preloadPictures';
  import { isVideoDetail, mediaNoun } from '$lib/library/mediaKind';
  import { PictureLoad } from '$lib/library/pictureLoad.svelte';
  import { hasReadings } from '$lib/library/plateView';
  import { identityTextWords } from '$lib/identityText/wordsStore.svelte';
  import { plateReadings } from '$lib/library/plateReadings.svelte';
  import type { PhotoViewerState } from '$lib/library/photoViewerState.svelte';
  import { SLOTS } from '$lib/library/slots';
  import { contextOf, openAt, viewerBackWords } from '$lib/library/viewerContext';
  import { viewBeacon } from '$lib/library/viewBeacon';
  import { keymapStore } from '$stores/keymap.svelte';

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

  const MIN = 1;
  const MAX = 4;
  const STEP = 0.5;
  let zoom = $state(1);
  let showFaces = $state(false);
  let showText = $state(false);
  let showPlates = $state(false);
  // Drawing a face: the layer while the box is drawn, then the box waiting for a person.
  let drawing = $state(false);
  let drawn = $state<Box | null>(null);
  // Drawing a plate: the same layer, started from the info panel's "Add a plate" (the store's
  // `drawing`), then the box waiting for the text.
  let drawnPlate = $state<Box | null>(null);
  const plateSubject = $derived({
    noun: 'plate',
    confirm: identityTextWords.control('add_plate').label,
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

  let stageW = $state(0);
  let stageH = $state(0);
  let loaded = $state(false);
  // A 360 photo opens as a sphere; one the viewer cannot load as a sphere is shown flat.
  let panoramaFailed = $state(false);
  const picture = new PictureLoad();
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
  const aspect = $derived(detail ? detail.width / detail.height : 1.5);
  // The picture fills the stage along its tighter side at zoom 1; zoom scales that box, and
  // the stage scrolls when it grows past it.
  const fit = $derived(Math.min(stageW, stageH * aspect));
  const boxW = $derived(Math.max(0, fit * zoom));
  const boxH = $derived(boxW / aspect);
  const name = $derived(detail?.title || detail?.file_name || 'Photo');

  // A new photo starts unzoomed; its faces are asked for again.
  $effect(() => {
    const opened = openedId;
    const leave = opened ? viewBeacon.noteAfterDwell(opened) : undefined;
    zoom = 1;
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
    picture.reset();
    // Leaving before the dwell is over drops the view: a plain load writes nothing.
    return leave;
  });
  // The other version of the photo is another picture: a failure of the first is not its.
  $effect(() => {
    void showOriginal;
    picture.reset();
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
  const annotations = $derived(detail?.annotations);
  const faceCount = $derived(detail?.faces.length ?? 0);
  const hasText = $derived(detail?.has_text_lines ?? false);
  // The plates toggle is offered only for a photo the plate pass read plates in.
  const hasPlates = $derived(!!detail && hasReadings(detail.identity_text));
  const platesInContext = $derived(!!contextOf(page.url).filter.identity_text);
  $effect(() => {
    if (showPlates && hasPlates && openedId) void plateReadings.ensure(openedId);
  });
  const glyph = (id: string) => keymapStore.glyph(id);

  const more = $derived<MenuItem[]>([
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
            disabled: zoom >= MAX,
            onselect: () => zoomBy(STEP),
          },
          {
            id: 'zoom-out',
            label: 'Zoom out',
            icon: 'zoom-out' as const,
            disabled: zoom <= MIN,
            onselect: () => zoomBy(-STEP),
          },
          {
            id: 'zoom-reset',
            label: 'Fit to screen (100%)',
            icon: 'maximize' as const,
            disabled: zoom === MIN,
            onselect: () => (zoom = MIN),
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

  function zoomBy(delta: number): void {
    zoom = Math.min(MAX, Math.max(MIN, zoom + delta));
  }

  function onkeydown(e: KeyboardEvent): void {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const t = e.target;
    if (t instanceof HTMLElement && /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName)) return;
    if (document.querySelector('[role=dialog][data-dialog=edit]')) return;
    if (!flat) return;
    if (e.key === '+' || e.key === '=') zoomBy(STEP);
    else if (e.key === '-') zoomBy(-STEP);
    else if (e.key === '0') zoom = 1;
    else return;
    e.preventDefault();
  }

  const BAR = 'touch:min-h-11';
  const favouriteLabel = $derived(
    annotations?.favourite ? ACT_LABELS.unfavourite : ACT_LABELS.favourite,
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
  <div
    class="flex shrink-0 items-center gap-1 border-b border-line bg-surface-1 px-2 py-1.5 md:gap-2 md:px-3"
  >
    <BackButton
      label={viewerBackWords(contextOf(page.url))}
      shortcut={glyph('library.escape')}
      onback={onclose}
      data-testid="viewer-close"
    />
    <div class="min-w-0 flex-1">
      <!-- No class on the h1: a page title is PageHeader's, and this frame is the page. -->
      <div class="text-title font-semibold text-fg-1">
        <h1
          style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap"
          title={name}
        >
          {name}
        </h1>
      </div>
      {#if viewer.position !== null && viewer.total !== null}
        <p class="text-meta text-fg-3 tabular-nums" data-testid="viewer-position">
          {viewer.position + 1} of {viewer.totalCapped
            ? `${viewer.total.toLocaleString()}+`
            : viewer.total.toLocaleString()}
        </p>
      {/if}
    </div>
    {#if flat}
      <div class="max-md:hidden flex items-center gap-1" role="group" aria-label="Zoom">
        <Button
          variant="ghost"
          size="sm"
          icon="zoom-out"
          aria-label="Zoom out"
          title={noPhoto ?? 'Zoom out'}
          disabled={!detail || zoom <= MIN}
          disabledReason={noPhoto ?? 'The photo is already at its smallest size.'}
          onclick={() => zoomBy(-STEP)}
        />
        <span
          class="w-12 text-center text-meta text-fg-2 tabular-nums"
          data-testid="viewer-zoom"
        >
          {Math.round(zoom * 100)}%
        </span>
        <Button
          variant="ghost"
          size="sm"
          icon="zoom-in"
          aria-label="Zoom in"
          title={noPhoto ?? 'Zoom in'}
          disabled={!detail || zoom >= MAX}
          disabledReason={noPhoto ?? 'The photo is already at its largest size.'}
          onclick={() => zoomBy(STEP)}
        />
      </div>
    {/if}
    <Button
      variant="ghost"
      icon="favourite"
      aria-label={favouriteLabel}
      aria-pressed={annotations?.favourite ?? false}
      title={noPhoto ?? `${favouriteLabel} (${glyph('library.favourite')})`}
      class="{BAR} {annotations?.favourite ? 'text-danger-text' : ''}"
      loading={busy === 'favourite' || busy === 'unfavourite'}
      disabled={!detail ||
        (busy !== null && busy !== 'favourite' && busy !== 'unfavourite')}
      data-testid="viewer-favourite"
      onclick={() => onact('favourite')}
    />
    {#if flat}
      <Button
        variant="ghost"
        icon="faces"
        aria-label={showFaces ? 'Hide faces' : 'Show faces'}
        aria-pressed={showFaces}
        title={!detail
          ? noPhoto
          : faceCount === 0
            ? 'No faces were found in this photo'
            : showFaces
              ? 'Hide faces'
              : `Show faces (${plural(faceCount, 'face')})`}
        class="{BAR} {showFaces ? 'text-info-text' : ''}"
        disabled={!detail || faceCount === 0}
        data-testid="viewer-faces"
        onclick={() => (showFaces = !showFaces)}
      />
      <Button
        variant="ghost"
        icon="square-dashed"
        aria-label="Add a face"
        aria-pressed={drawing}
        title={noPhoto ?? 'Draw a box round a face the detector missed'}
        class="max-md:hidden {BAR} {drawing ? 'text-info-text' : ''}"
        disabled={!detail}
        data-testid="viewer-draw-face"
        onclick={() => (drawing = !drawing)}
      />
    {/if}
    {#if hasPlates && flat}
      <Button
        variant="ghost"
        icon="car"
        aria-label={showPlates ? 'Hide plates' : 'Show plates'}
        aria-pressed={showPlates}
        title={showPlates ? 'Hide plates' : 'Show the plates read in this photo'}
        class="{BAR} {showPlates ? 'text-info-text' : ''}"
        data-testid="viewer-plates"
        onclick={() => (showPlates = !showPlates)}
      />
    {/if}
    {#if hasText && flat}
      <Button
        variant="ghost"
        icon="type"
        aria-label={showText ? 'Stop selecting text' : 'Select text'}
        aria-pressed={showText}
        title={showText ? 'Stop selecting text' : 'Select the text in this photo'}
        class="{BAR} {showText ? 'text-info-text' : ''}"
        data-testid="viewer-text"
        onclick={() => (showText = !showText)}
      />
    {/if}
    {#if lookupAvailable && !video}
      <Button
        variant="ghost"
        icon="look-up"
        aria-label="What is this?"
        aria-pressed={lookingUp}
        title={noPhoto ?? 'Ask what this photo shows'}
        class="max-md:hidden {BAR} {lookingUp ? 'text-info-text' : ''}"
        disabled={!detail}
        data-testid="viewer-lookup"
        onclick={() => (lookingUp = true)}
      />
    {/if}
    {#if info}
      <Button
        variant="ghost"
        icon="info"
        aria-label={infoShown
          ? `Hide the ${noun} information`
          : `Show the ${noun} information`}
        aria-pressed={infoShown}
        title={noPhoto ??
          (infoShown ? `Hide the ${noun} information` : `Show the ${noun} information`)}
        disabled={!detail}
        class={BAR}
        data-testid="viewer-info-toggle"
        onclick={() => (infoOpen = !infoShown)}
      />
    {/if}
    <Menu
      label="More"
      items={more}
      align="end"
      triggerClass="btn btn-ghost {BAR}"
      triggerTestid="viewer-more"
      disabled={!detail}
      disabledReason={noPhoto}
    />
  </div>

  {#each SLOTS['viewer.banner'] as Banner, i (i)}
    {#if detail}<Banner photo={detail} />{/if}
  {/each}

  <div class="flex min-h-0 flex-1">
    <div class="relative flex min-h-0 min-w-0 flex-1 flex-col">
      <div
        class="relative min-h-0 flex-1 overflow-auto"
        bind:clientWidth={stageW}
        bind:clientHeight={stageH}
        data-testid="viewer-stage"
      >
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
          <div class="flex min-h-full min-w-full">
            <div
              class="relative m-auto shrink-0 bg-surface-2"
              style:width="{boxW}px"
              style:height="{boxH}px"
            >
              {#key picture.attempt}
                <img
                  src={pictureUrl}
                  alt={name}
                  class="size-full object-contain transition-opacity duration-150 {loaded
                    ? 'opacity-100'
                    : 'opacity-0'}"
                  fetchpriority="high"
                  decoding="async"
                  data-testid="viewer-image"
                  onload={() => (loaded = true)}
                  onerror={() => void picture.failed(pictureUrl)}
                />
              {/key}
              {#if picture.failure}
                <div
                  class="absolute inset-0 flex items-center justify-center overflow-auto p-4"
                  data-testid="viewer-picture-failed"
                >
                  <div class="w-full max-w-md">
                    <ErrorState
                      title="This photo could not be shown"
                      message={picture.failure.message}
                      onretry={() => picture.retry()}
                    />
                  </div>
                </div>
              {/if}
              <MotionPlayer photo={detail} />
              <VersionToggle
                photo={detail}
                {showOriginal}
                ontoggle={() => (showOriginal = !showOriginal)}
              />
              {#if showText}
                <TextLayer imageId={openedId} width={boxW} height={boxH} />
              {/if}
              {#if drawing}
                <DrawFace
                  onconfirm={(box) => (drawn = box)}
                  oncancel={() => void stopDrawing()}
                />
              {/if}
              {#if plateReadings.drawing}
                <DrawFace
                  subject={plateSubject}
                  onconfirm={(box) => (drawnPlate = box)}
                  oncancel={() => (plateReadings.drawing = false)}
                />
              {/if}
              {#if showFaces}
                <FaceBoxes faces={detail.faces} />
              {/if}
              {#if showPlates && hasPlates && plateReadings.imageId === openedId}
                <PlateBoxes readings={plateReadings.readings} />
              {/if}
            </div>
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
        class="absolute top-1/2 left-2 -translate-y-1/2 touch:min-h-11 touch:min-w-11"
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
        class="absolute top-1/2 right-2 -translate-y-1/2 touch:min-h-11 touch:min-w-11"
        disabled={!viewer.nextId}
        disabledReason="This is the last photo."
        data-testid="viewer-next"
        onclick={() => viewer.nextId && onstep(viewer.nextId)}
      />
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
