<script lang="ts">
  /**
   * The flat picture of the photo viewer: the deep-zoom stage with the layers a photo can carry,
   * mounted in the stage's overlay so each follows every zoom and pan: the Live Photo motion, the
   * selectable text, the box drawn for a missed face or plate, the faces and the plates, the focus
   * overlay, and the served blur and cover of what the person chose to cover (last, so nothing
   * shows through). The edited version of a photo is drawn as one picture; every other photo is its served pyramid.
   * A picture that does not load shows the typed reason with Retry.
   */
  import { displayPath, motionFile } from '$components/library/bundles/bundleView';
  import MotionPlayer from '$components/library/bundles/MotionPlayer.svelte';
  import VersionToggle from '$components/library/bundles/VersionToggle.svelte';
  import PlateBoxes from '$components/library/plates/PlateBoxes.svelte';
  import FocusOverlay from '$components/library/viewer/FocusOverlay.svelte';
  import DeepZoomStage from '$components/library/viewer/DeepZoomStage.svelte';
  import type { Box } from '$components/library/viewer/drawBox';
  import DrawFace from '$components/library/viewer/DrawFace.svelte';
  import FaceBoxes from '$components/library/viewer/FaceBoxes.svelte';
  import TextLayer from '$components/library/viewer/TextLayer.svelte';
  import RedactLayer from '$components/privacy/RedactLayer.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import type {
    FocusMap,
    PhotoDetail,
    PlateTextReading,
  } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';
  import type { PictureLoad } from '$lib/library/pictureLoad.svelte';
  import type { NormBox, Viewport } from '$lib/library/zoomPan';

  interface Subject {
    noun: string;
    confirm: string;
    icon: 'faces' | 'car';
  }
  interface Props {
    detail: PhotoDetail;
    name: string;
    picture: PictureLoad;
    showOriginal: boolean;
    showFaces: boolean;
    showText: boolean;
    /** The served sharpness grid, drawn while the focus overlay is on; null when it is off. */
    focusMap: FocusMap | null;
    /** The plates are drawn: the toggle is on and the readings of this photo are in. */
    plates: readonly PlateTextReading[] | null;
    drawingFace: boolean;
    drawingPlate: boolean;
    plateSubject: Subject;
    onloaded: () => void;
    ontoggleoriginal: () => void;
    onviewport: (viewport: Viewport, scale: number) => void;
    ongesture: () => void;
    onfaceconfirm: (box: Box) => void;
    onfacecancel: () => void;
    onplateconfirm: (box: Box) => void;
    onplatecancel: () => void;
  }
  let {
    detail,
    name,
    picture,
    showOriginal,
    showFaces,
    showText,
    focusMap,
    plates,
    drawingFace,
    drawingPlate,
    plateSubject,
    onloaded,
    ontoggleoriginal,
    onviewport,
    ongesture,
    onfaceconfirm,
    onfacecancel,
    onplateconfirm,
    onplatecancel,
  }: Props = $props();

  /** A viewport this close to fit is the whole photo. */
  const FIT_REL = 1.01;

  let stage: DeepZoomStage | undefined = $state();

  // A flag changed on the photo hands over a new detail of the same photo: the layers are keyed by the
  // id, which is equal, so they are not read again.
  const imageId = $derived(detail.image_id);
  const shown = $derived(displayPath(detail, showOriginal));
  // The edited render is a file of its own: drawn as one picture; the original is the pyramid.
  const edited = $derived(shown !== detail.preview_url);
  const levels = $derived(
    detail.levels.map((l) => ({ ...l, url: resolveApiUrl(l.url) })),
  );

  /** The whole photo in the stage. */
  export function fit(): void {
    stage?.fit();
  }
  /** Zooms about the centre by `factor`. */
  export function zoomBy(factor: number): void {
    stage?.zoomBy(factor);
  }
  /** One photo pixel per device pixel, about the centre. */
  export function trueSize(): void {
    stage?.trueSize();
  }
  /** One photo pixel per device pixel on a box of the photo. */
  export function focus(box: NormBox): void {
    stage?.focus(box);
  }
</script>

{#key `${picture.attempt}:${showOriginal}`}
  <DeepZoomStage
    bind:this={stage}
    levels={edited ? [] : levels}
    imageUrl={edited ? resolveApiUrl(shown) : undefined}
    width={detail.width}
    height={detail.height}
    label={name}
    onload={onloaded}
    onerror={(url) => void picture.failed(url)}
    {onviewport}
    {ongesture}
  >
    {#snippet overlay({ rect, viewport })}
      <!-- The motion takes the pointer (hover and press play it), so it covers the photo only at fit:
           zoomed in, the drag and the wheel belong to the stage. -->
      {#if motionFile(detail) && viewport.rel <= FIT_REL}
        <div class="pointer-events-auto absolute inset-0">
          <MotionPlayer photo={detail} />
        </div>
      {/if}
      {#if showText}
        <div class="pointer-events-auto absolute inset-0">
          <TextLayer {imageId} width={rect.width} height={rect.height} />
        </div>
      {/if}
      {#if drawingFace}
        <div class="pointer-events-auto absolute inset-0">
          <DrawFace onconfirm={onfaceconfirm} oncancel={onfacecancel} />
        </div>
      {/if}
      {#if drawingPlate}
        <div class="pointer-events-auto absolute inset-0">
          <DrawFace
            subject={plateSubject}
            onconfirm={onplateconfirm}
            oncancel={onplatecancel}
          />
        </div>
      {/if}
      {#if showFaces}
        <FaceBoxes faces={detail.faces} />
      {/if}
      {#if plates}
        <PlateBoxes readings={plates} />
      {/if}
      {#if focusMap}
        <FocusOverlay map={focusMap} width={rect.width} height={rect.height} />
      {/if}
      <RedactLayer boxes={detail.redact} pending={detail.redact_pending} />
    {/snippet}
  </DeepZoomStage>
{/key}
<VersionToggle photo={detail} {showOriginal} ontoggle={ontoggleoriginal} />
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
