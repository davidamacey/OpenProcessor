<script lang="ts">
  /**
   * The bar over the photo viewer: back, the photo's name and place in its context, the zoom
   * (out, the percent of true size, in, Fit, 100%, the sharpest face or the subject), the acts of
   * a flat photo (favourite, faces, add a face, plates, text, look-up), the information panel and
   * the More menu. It holds no state of its own: the viewer owns every toggle and passes the
   * decisions in, so each control is one prop and one callback.
   */
  import BackButton from '$components/ui/BackButton.svelte';
  import Button from '$components/ui/Button.svelte';
  import Menu, { type MenuItem } from '$components/ui/Menu.svelte';
  import type { PhotoDetail } from '$contracts/ts/libraryWire';
  import { plural } from '$lib/format/plural';
  import { ACT_LABELS } from '$lib/library/bulkActions';
  import { keymapStore } from '$stores/keymap.svelte';

  export type ZoomAct = 'in' | 'out' | 'fit' | 'true' | 'focus';

  interface Props {
    detail: PhotoDetail | null;
    name: string;
    backLabel: string;
    /** "12 of 412", or null while the place in the context is not known. */
    position: string | null;
    /** The flat picture's acts are offered; a sphere and a video have none. */
    flat: boolean;
    video: boolean;
    noun: string;
    /** Why the acts that need a photo are off, or undefined once there is one. */
    noPhoto: string | undefined;
    busy: string | null;
    zoomPercent: number | null;
    atFit: boolean;
    atMost: boolean;
    /** The served places to zoom to: the focus button is offered when there is one. */
    focusCount: number;
    faceCount: number;
    hasPlates: boolean;
    hasText: boolean;
    lookupAvailable: boolean;
    hasInfo: boolean;
    infoShown: boolean;
    showFaces: boolean;
    showPlates: boolean;
    showText: boolean;
    /** The focus overlay is on, is being read, or cannot be had (`overlayWhy` says why). */
    showOverlay: boolean;
    overlayLoading: boolean;
    overlayWhy: string | undefined;
    drawing: boolean;
    lookingUp: boolean;
    more: MenuItem[];
    onclose: () => void;
    onact: (id: 'favourite') => void;
    onzoom: (act: ZoomAct) => void;
    ontoggle: (
      what: 'faces' | 'plates' | 'text' | 'draw' | 'lookup' | 'info' | 'overlay',
    ) => void;
  }
  let {
    detail,
    name,
    backLabel,
    position,
    flat,
    video,
    noun,
    noPhoto,
    busy,
    zoomPercent,
    atFit,
    atMost,
    focusCount,
    faceCount,
    hasPlates,
    hasText,
    lookupAvailable,
    hasInfo,
    infoShown,
    showFaces,
    showPlates,
    showText,
    showOverlay,
    overlayLoading,
    overlayWhy,
    drawing,
    lookingUp,
    more,
    onclose,
    onact,
    onzoom,
    ontoggle,
  }: Props = $props();

  const BAR = 'touch:min-h-11';
  const glyph = (id: string) => keymapStore.glyph(id);
  const favourite = $derived(detail?.annotations.favourite ?? false);
  const favouriteLabel = $derived(
    favourite ? ACT_LABELS.unfavourite : ACT_LABELS.favourite,
  );
  const infoWords = $derived(
    infoShown ? `Hide the ${noun} information` : `Show the ${noun} information`,
  );
</script>

<div
  class="flex shrink-0 items-center gap-1 border-b border-line bg-surface-1 px-2 py-1.5 md:gap-2 md:px-3"
>
  <BackButton
    label={backLabel}
    shortcut={glyph('library.escape')}
    onback={onclose}
    data-testid="viewer-close"
  />
  <div class="min-w-0 flex-1">
    <!-- No class on the h1: a page title is PageHeader's, and this frame is the page. -->
    <div class="text-title font-semibold text-fg-1">
      <h1 style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title={name}>
        {name}
      </h1>
    </div>
    {#if position !== null}
      <p class="text-meta text-fg-3 tabular-nums" data-testid="viewer-position">
        {position}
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
        disabled={!detail || atFit}
        disabledReason={noPhoto ?? 'The whole photo is already in view.'}
        onclick={() => onzoom('out')}
      />
      <span
        class="w-12 text-center text-meta text-fg-2 tabular-nums"
        data-testid="viewer-zoom"
      >
        {zoomPercent === null ? '' : `${zoomPercent}%`}
      </span>
      <Button
        variant="ghost"
        size="sm"
        icon="zoom-in"
        aria-label="Zoom in"
        title={noPhoto ?? 'Zoom in'}
        disabled={!detail || atMost}
        disabledReason={noPhoto ?? 'The photo is already at its largest size.'}
        onclick={() => onzoom('in')}
      />
      <Button
        variant="ghost"
        size="sm"
        icon="maximize"
        aria-label="Fit"
        title={noPhoto ?? `Fit the whole photo (${glyph('library.viewer_fit')})`}
        disabled={!detail || atFit}
        disabledReason={noPhoto ?? 'The whole photo is already in view.'}
        data-testid="viewer-fit"
        onclick={() => onzoom('fit')}
      />
      <Button
        variant="ghost"
        size="sm"
        aria-label="100%"
        title={noPhoto ?? 'One photo pixel for each screen pixel'}
        disabled={!detail}
        disabledReason={noPhoto}
        data-testid="viewer-true-size"
        onclick={() => onzoom('true')}
      >
        100%
      </Button>
    </div>
  {/if}
  {#if flat && focusCount > 0}
    <Button
      variant="ghost"
      icon="focus-face"
      aria-label="Zoom to the sharpest face or the subject"
      title="Zoom to the sharpest face or the subject ({glyph(
        'library.viewer_focus',
      )}); press again for the next"
      class={BAR}
      data-testid="viewer-focus"
      onclick={() => onzoom('focus')}
    />
  {/if}
  <Button
    variant="ghost"
    icon="favourite"
    aria-label={favouriteLabel}
    aria-pressed={favourite}
    title={noPhoto ?? `${favouriteLabel} (${glyph('library.favourite')})`}
    class="{BAR} {favourite ? 'text-danger-text' : ''}"
    loading={busy === 'favourite' || busy === 'unfavourite'}
    disabled={!detail ||
      (busy !== null && busy !== 'favourite' && busy !== 'unfavourite')}
    data-testid="viewer-favourite"
    onclick={() => onact('favourite')}
  />
  {#if flat}
    <Button
      variant="ghost"
      icon="focus-overlay"
      aria-label={showOverlay ? 'Hide sharpness' : 'Show where the photo is sharp'}
      aria-pressed={showOverlay}
      title={overlayWhy ??
        noPhoto ??
        `${showOverlay ? 'Hide' : 'Show'} where the photo is sharp (${glyph(
          'library.viewer_focus_overlay',
        )})`}
      class="{BAR} {showOverlay ? 'text-info-text' : ''}"
      loading={overlayLoading}
      disabled={!detail || overlayWhy !== undefined}
      disabledReason={overlayWhy ?? noPhoto}
      data-testid="viewer-focus-overlay"
      onclick={() => ontoggle('overlay')}
    />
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
      onclick={() => ontoggle('faces')}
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
      onclick={() => ontoggle('draw')}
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
      onclick={() => ontoggle('plates')}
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
      onclick={() => ontoggle('text')}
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
      onclick={() => ontoggle('lookup')}
    />
  {/if}
  {#if hasInfo}
    <Button
      variant="ghost"
      icon="info"
      aria-label={infoWords}
      aria-pressed={infoShown}
      title={noPhoto ?? infoWords}
      disabled={!detail}
      class={BAR}
      data-testid="viewer-info-toggle"
      onclick={() => ontoggle('info')}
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
