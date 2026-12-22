<!--
  The /review item panes: the source image, the crop (or the multi-box
  canvas with its box chips), and the scrolling metadata pane under it with
  the item rows, the slot panel or the queue actions, the class strip and
  the Details disclosure.
-->
<script lang="ts">
  import MultiBoxCanvas from '$lib/components/MultiBoxCanvas.svelte';
  import SourceImageOverlay from '$lib/components/SourceImageOverlay.svelte';
  import CropPreviewOutline from '$lib/components/review/CropPreviewOutline.svelte';
  import ReviewClassButtons from '$lib/components/review/ReviewClassButtons.svelte';
  import ReviewItemMeta from '$lib/components/review/ReviewItemMeta.svelte';
  import ReviewSlotPanel from '$lib/components/review/ReviewSlotPanel.svelte';
  import VectorRefreshNotice from '$lib/components/review/VectorRefreshNotice.svelte';
  import { resolve } from '$app/paths';
  import Kbd from '$components/ui/Kbd.svelte';
  import Segmented from '$components/ui/Segmented.svelte';
  import { classSourcesStore } from '$stores/classSources.svelte';
  import { keymapStore } from '$stores/keymap.svelte';
  import { getPreviewUrl, type CropPreviewMode } from '$lib/api_cropRead';
  import { similarHref } from '$lib/projectPaths';
  import { fetchSourceMissing, type SourceMissing } from '$lib/sourceMissing';
  import SourceMissingBadge from '$lib/components/SourceMissingBadge.svelte';
  import { slotOf } from '$lib/annotations/cropSlots';
  import { toCanvasBoxes } from '$lib/annotations/multiBox';
  import type { ReviewItemActions } from '$lib/review/reviewItemActions.svelte';
  import { formatDay } from '$lib/format/date';
  import { kg } from '$lib/review/reviewKeys';
  import type { ReviewQueueLoader } from '$lib/review/reviewQueueLoader.svelte';
  import type { ReviewSlotActions } from '$lib/review/reviewSlotActions.svelte';
  import type { ReviewSlotEditController } from '$lib/review/reviewSlotEditController.svelte';
  import type { ReviewTabsController } from '$lib/review/reviewTabsController.svelte';
  import { isSlotTab } from '$lib/reviewTabs';
  import type { ReviewItem } from '$lib/types_review';

  interface Props {
    current: ReviewItem;
    tabs: ReviewTabsController;
    loader: ReviewQueueLoader;
    actions: ReviewItemActions;
    /** Opens the shared class picker for this item. */
    picker: { openPicker: () => void };
    edit: ReviewSlotEditController;
    slot: ReviewSlotActions;
  }

  let { current, tabs, loader, actions, picker, edit, slot }: Props = $props();

  /** The day a label was written, from the served timestamp. */

  /** Under `lg` the source image is a 120 px strip under the crop; a tap opens it. */
  let sourceOpen = $state(false);
  let sourceMissing = $state<SourceMissing | null>(null);
  /** The crop is shown with its surroundings by default; "Tight" is the box alone, enlarged. */
  let previewMode = $state<CropPreviewMode>('context');
  const PREVIEW_MODES = [
    {
      value: 'context',
      label: 'Context',
      title: 'The box with its surroundings, outlined',
    },
    { value: 'tight', label: 'Tight', title: 'The box alone, enlarged' },
  ];
  $effect(() => {
    void current.id;
    sourceMissing = null;
  });

  const tab = $derived(tabs.tab);
  const activeSlot = $derived(tabs.activeSlot);
  const multiBox = $derived(edit.multiBox);
  const isMultiBoxSlot = $derived(edit.isMultiBoxSlot);
  const editMode = $derived(edit.editMode);
  const slotLabels = $derived(edit.slotLabels);
  const cropDisplayStyle = $derived(edit.cropDisplayStyle);
  const multiBoxRingColor = $derived(edit.multiBoxRingColor);
  const multiBoxDashed = $derived(edit.multiBoxDashed);
  const multiBoxStateLabel = $derived(edit.multiBoxStateLabel);
  const canConfirm = $derived(actions.canConfirm);
  const confirmAndAdvance = $derived(actions.confirmAndAdvance);
  const skip = $derived(actions.skip);
  const discard = $derived(actions.discard);
  const undoLast = $derived(actions.undoLast);

  // the served per-box `locked` flag, by box id, for the canvas's
  // lock glyph (the editable working set carries no `locked`).
  const lockedBoxIds = $derived<Set<string>>(
    new Set(
      (activeSlot && current ? (slotOf(current, activeSlot)?.subBoxes ?? []) : [])
        .filter((b) => b.locked === true && b.boxId != null)
        .map((b) => b.boxId as string),
    ),
  );
</script>

<!-- Source image with bbox. The grid stretches both panes to the taller crop pane; this one
     sizes to its image (lg:self-start) so no empty block is left under the picture. -->
<div
  class="order-2 flex flex-col surface p-2 lg:order-none lg:h-auto lg:max-h-full lg:min-h-0 lg:self-start {sourceOpen
    ? 'h-[50vh]'
    : 'h-[120px]'}"
  data-testid="review-source-panel"
>
  <div class="mb-2 flex items-center gap-2 px-1 text-meta text-fg-2">
    <span>Source</span>
    <span class="grow"></span>
    <span>{current.source ?? ''}</span>
    <button
      type="button"
      class="btn-sm btn-ghost lg:hidden"
      aria-expanded={sourceOpen}
      data-testid="review-source-toggle"
      onclick={() => (sourceOpen = !sourceOpen)}
    >
      {sourceOpen ? 'Collapse' : 'Expand'}
    </button>
  </div>
  <!-- V-3: top-aligned, so on a tall pane the image sits at the top
       rather than mid-way down an empty black panel. -->
  <div class="flex min-h-0 flex-1 items-start justify-center bg-surface-2">
    <!-- Boxes/labels are drawn client-side from
         GET {API_PREFIX}/images/{image_id} over the clean pixels. -->
    {#if current.image_id}
      <SourceImageOverlay
        imageId={current.image_id}
        selectedCropId={current.id}
        maxDim={1600}
        align="start"
        spotlight
        controlsClass={sourceOpen ? '' : 'max-lg:hidden'}
      />
    {:else}
      <p class="text-meta text-fg-3">No source image is recorded for this item.</p>
    {/if}
  </div>
</div>

<!-- Crop + meta -->
<div
  class="order-1 flex flex-col surface p-2 lg:order-none lg:min-h-0"
  data-testid="review-crop-panel"
>
  <div class="mb-2 flex items-center gap-2 px-1 text-meta text-fg-2">
    <span>Crop</span>
    <Segmented
      label="Crop view"
      size="sm"
      options={PREVIEW_MODES}
      value={previewMode}
      onchange={(v) => {
        previewMode = v as CropPreviewMode;
        sourceMissing = null;
      }}
    />
    <span class="grow"></span>
    <code>{current.id.slice(0, 12)}…</code>
  </div>
  <!-- M2/M12 (2026-09-24 interactive pass): shrink-0 + a floor
       height so this panel never collapses toward 0px when the
       content below it (Details, slot fields) grows past the
       column's fixed height — that content scrolls in its own
       region instead of squeezing the image.
       DQ-M5: `max-h-[40%]` is the other half of the fix — a ceiling
       on top of that floor, so a tall/tiny crop's `h-full` fill (the
       phase-A p9 "upscale to fit" behavior) can no longer consume
       the whole panel and push Reason/Proposed/Confirm-Skip-Discard
       off-screen. The floor itself came down from M2/M12's original
       300px to 210px in the same pass: at a real 1280×720 viewport
       the 300px floor alone (before any tall crop even enters the
       picture) already pushed the action buttons 3px past the
       bottom edge — e2e/stubbed/test_review_crop_viewport.py
       pins this exact budget. 210px keeps a region sub-box legible
       (the box canvas is still square-aspect within it) while fitting.
       Verified at 1280×720, 1600×1000 and 1920×1080 — see
       artifacts_local/cw-live/phase-b-fixes/. -->
  <!-- F8 D4: overflow-hidden so a region canvas never paints over the
       first metadata row (the Reason row read half-clipped). -->
  <div
    class="relative flex h-[210px] shrink-0 items-center justify-center overflow-hidden bg-surface-0 lg:h-auto lg:max-h-[40%] lg:min-h-[210px]"
  >
    {#if isMultiBoxSlot && activeSlot}
      <!-- Multi-box:
           every box drawn at once, numbered by list position. Same
           select/add/delete/Tab interaction in scan and edit mode;
           only edit mode allows geometry changes (readonly canvas
           in scan). -->
      <MultiBoxCanvas
        bind:this={edit.slotCanvas}
        thumbnailUrl={current.thumbnail_url}
        boxes={toCanvasBoxes(multiBox.boxes, activeSlot!.label.title, lockedBoxIds)}
        selectedIndex={multiBox.selectedIndex}
        busy={multiBox.busy}
        readonly={!editMode}
        maxBoxes={multiBox.maxBoxes}
        ringColorFor={multiBoxRingColor}
        dashedFor={multiBoxDashed}
        onselect={(i) => multiBox.select(i)}
        onnext={() => multiBox.next()}
        onmove={(_i, box) => multiBox.moveSelected(box)}
        onadd={(box) => multiBox.addBox(box)}
        ondelete={() => multiBox.deleteSelected()}
        class="aspect-square w-auto h-full max-h-full min-w-0 max-w-full"
      />
    {:else}
      <!-- p9 (2026-09-24 interactive pass): `max-h-full max-w-full`
           only ever shrinks — a thumbnail smaller than its
           container (common at 1920, where this panel stretches
           to ~900px tall but the served thumb is a few hundred px)
           rendered at its tiny natural size instead of upscaling
           to fill the space. `h-full w-full` + object-contain fills
           the container either direction, still preserving aspect
           ratio.
           DQ-M5: unbounded, that fill upscaled a 98×106 crop to
           598-918px tall depending on viewport, pushing the actions
           below it off-screen — this is a regression from p9, which
           fit width but not height. The container above is now
           height-capped (`max-h-[40%]`); `cropDisplayStyle` (inline,
           from capCropDisplayStyle()) is the second half — it bounds
           the *rendered* size to at most CROP_UPSCALE_CAP× the
           crop's own natural pixels, read back via
           bind:naturalWidth/naturalHeight, so a tiny crop no longer
           blows up to fill whatever room the container has even
           when that room is generous. Empty until the image has
           loaded (natural size unknown), during which `h-full
           w-full` still applies as the pre-p9 fallback. -->
      {#if !sourceMissing}
        <div class="relative h-full w-full" style={cropDisplayStyle}>
          <img
            src={getPreviewUrl(current.preview_url, previewMode)}
            alt="crop"
            loading="lazy"
            decoding="async"
            bind:naturalWidth={edit.cropNaturalWidth}
            bind:naturalHeight={edit.cropNaturalHeight}
            class="h-full w-full object-contain"
            onerror={(e) => {
              void fetchSourceMissing((e.currentTarget as HTMLImageElement).src).then(
                (m) => (sourceMissing = m),
              );
            }}
          />
          <CropPreviewOutline
            cropId={current.id}
            mode={previewMode}
            boxKey={`${current.bbox_norm.cx},${current.bbox_norm.cy},${current.bbox_norm.w},${current.bbox_norm.h}`}
            naturalWidth={edit.cropNaturalWidth}
            naturalHeight={edit.cropNaturalHeight}
          />
        </div>
      {/if}
      {#if sourceMissing}
        <SourceMissingBadge missing={sourceMissing} />
      {/if}
    {/if}
  </div>

  {#if isMultiBoxSlot && activeSlot}
    <!-- One state chip per box, click to select (mirrors
         MultiBoxCanvas's numbered rings). The served
         region_set_complete === false means the VLM reported
         visible regions that are missing from the list. -->
    <div class="mt-2 flex flex-wrap gap-1" data-testid="multibox-chips">
      {#each multiBox.boxes as b, i (b.boxId ?? `new-${i}`)}
        <button
          type="button"
          class="chip {i === multiBox.selectedIndex
            ? 'border-info/60 bg-info/15 text-info-text'
            : 'border-line-strong bg-surface-1 text-fg-2 hover:bg-surface-2'}"
          onclick={() => multiBox.select(i)}
        >
          #{i + 1}
          {multiBoxStateLabel(b.state)}
        </button>
      {/each}
      {#if multiBox.boxes.length === 0}
        <span class="text-caption text-fg-3">no boxes</span>
      {/if}
      {#if current && slotOf(current, activeSlot)?.boxSet?.setComplete === false}
        <span
          class="chip border-warn/40 bg-warn/15 text-warn-text"
          title="The VLM reported visible regions that are missing from this list"
          data-testid="set-incomplete"
        >
          set incomplete
        </span>
      {/if}
      {#if multiBox.maxBoxes != null}
        <!-- The served region_profile.limits.max_boxes_per_write —
             never a client-guessed cap. -->
        <span
          class="text-caption text-fg-3"
          title="Served limit on boxes per write (region_profile.limits.max_boxes_per_write)"
        >
          {multiBox.boxes.length} / {multiBox.maxBoxes} max
        </span>
      {/if}
    </div>
    {#if current}
      <VectorRefreshNotice cropId={current.id} refresh={multiBox.vectorRefresh} />
    {/if}
  {/if}

  <!-- Everything below the image scrolls in its own region — the
       image above keeps its floor height regardless of how much
       metadata/Details content is open. -->
  <div
    class="mt-3 pr-1 lg:min-h-0 lg:flex-1 lg:overflow-y-auto"
    data-testid="review-meta-pane"
  >
    <ReviewItemMeta
      {current}
      {activeSlot}
      {isMultiBoxSlot}
      opinion={actions.opinion}
      searchScores={loader.searchScores}
      acceptModelClass={actions.acceptModelClass}
      keepLabel={actions.keepLabel}
    />

    {#if loader.semanticSearchAvailable}
      <!-- A link, not a button: it navigates and opens in a new tab. -->
      <a
        class="btn-sm mt-2 inline-block border border-line-strong bg-surface-1 text-meta text-fg-1 hover:bg-surface-2"
        href={resolve(similarHref(current.id))}
        data-testid="review-similar"
      >
        More like this
      </a>
    {/if}

    {#if activeSlot && slotLabels}
      <ReviewSlotPanel {current} {activeSlot} {slotLabels} {edit} {slot} {skip} />
    {:else if current.class_validated}
      <!-- Already validated by a person or an import: nothing to confirm, so no Confirm. -->
      <p class="mt-3 text-meta text-fg-2" data-testid="review-validated">
        Already validated · {classSourcesStore.labelFor(current.label_source)} · {formatDay(
          current.updated_at,
        )}
      </p>
      <div
        class="sticky bottom-0 z-10 mt-2 flex flex-wrap gap-2 bg-surface-1 py-1"
        data-testid="review-actions"
      >
        <button
          class="btn btn-primary"
          type="button"
          onclick={skip}
          data-testid="review-next"
        >
          Next <Kbd combo={keymapStore.combo('review.skip')} />
        </button>
        <button
          class="btn"
          type="button"
          onclick={picker.openPicker}
          data-testid="review-change-class"
        >
          Change class
        </button>
        <button class="btn btn-danger" type="button" onclick={discard}>Discard</button>
        <button class="btn" type="button" onclick={undoLast}>Undo</button>
      </div>
    {:else}
      <div
        class="sticky bottom-0 z-10 mt-3 flex flex-wrap gap-2 bg-surface-1 py-1"
        data-testid="review-actions"
      >
        <button
          class="btn btn-primary"
          type="button"
          onclick={confirmAndAdvance}
          disabled={!canConfirm}
          title={canConfirm
            ? undefined
            : `No proposed class on this item — press ${kg('review.queue.class_picker')} or ${kg('review.queue.confirm')} to search.`}
        >
          Confirm <Kbd combo={keymapStore.combo('review.queue.confirm')} />
        </button>
        <button class="btn" type="button" onclick={skip}>
          Skip <Kbd combo={keymapStore.combo('review.skip')} />
        </button>
        <button class="btn btn-danger" type="button" onclick={discard}>
          Discard <Kbd combo={keymapStore.combo('review.queue.discard')} />
        </button>
        <button class="btn" type="button" onclick={undoLast}>
          Undo <Kbd combo={keymapStore.combo('review.undo')} />
        </button>
      </div>
    {/if}

    <!-- Most-validated classes — click to label OR press the per-class
       hotkey configured on /classes. Hotkey badges only show for
       classes the user has explicitly bound (otherwise the strip is
       still clickable, just no kbd hint). The class strip is hidden
       on the regions tab; class assignment isn't relevant there. -->
    {#if !isSlotTab(tab)}
      <ReviewClassButtons
        topClasses={actions.topClasses}
        assign={actions.assign}
        openPicker={picker.openPicker}
      />
    {/if}
  </div>
</div>
