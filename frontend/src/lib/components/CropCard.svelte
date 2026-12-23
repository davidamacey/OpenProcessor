<script lang="ts">
  import Button from '$components/ui/Button.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import { tileSizeStore } from '$lib/library/tileSize.svelte';
  import { sourceBadge } from '$lib/sourceBadge';
  import { sourceShortCode } from '$lib/cropCardText';
  import { vlmEmptyReasonText } from '$lib/review/reviewCopy';
  import { classSourcesStore } from '$stores/classSources.svelte';
  import { getThumbUrl } from '$lib/api_cropRead';
  import { fetchSourceMissing, type SourceMissing } from '$lib/sourceMissing';
  import { THUMB_RETRY_DELAYS_MS } from '$lib/thumbnailRetry';
  import SourceMissingBadge from './SourceMissingBadge.svelte';
  import { reprocessVocabularyStore } from '$lib/stores/reprocessVocabulary.svelte';
  import type { BBoxNorm, Crop } from '$lib/types';
  import { slotOf, subBoxSlotFor } from '$lib/annotations/cropSlots';
  import { slotRegistry } from '$lib/annotations/registeredSlots';
  import type { SlotSpec } from '$lib/annotations/types';
  import { regionStatusesStore, toneBorderClass } from '$stores/regionStatuses.svelte';
  import SlotBboxEditor from './SlotBboxEditor.svelte';
  import SourceImageOverlay from './SourceImageOverlay.svelte';
  import ReprocessControl from './datasets/ReprocessControl.svelte';
  import EmbeddingStateBadge from './embedding/EmbeddingStateBadge.svelte';
  import { noVectorAnywhereCopy, noVectorEntries } from './embedding/embeddingCopy';
  import DetectorClass from './labelConfirmation/DetectorClass.svelte';
  import Modal from '$components/Modal.svelte';
  import AssistSuggestions from './assistRun/AssistSuggestions.svelte';

  interface Props {
    crop: Crop;
    /** Slot whose sub-box/ring this card overlays and edits. Defaults to
     *  `subBoxSlotFor` over the registered slots; with no sub-box slot the
     *  card shows no ring and no ✎. */
    slot?: SlotSpec;
    selected?: boolean;
    onclick?: (crop: Crop, e: MouseEvent) => void;
    onacceptVlm?: (crop: Crop) => void;
    onrejectVlm?: (crop: Crop) => void;
    /**
     * Optional callback fired after the slot editor saves a new
     * source-frame sub-box (or null for "not visible"). Lets the page
     * update local state without a full reload.
     */
    onslotsaved?: (cropId: string, item: Crop) => void;
    /**
     * Optional "open details" hook — wires the per-card "ⓘ" affordance
     * to a parent-owned CropDetailModal so the cluster grid can show the
     * same provenance metadata the review page does.
     */
    ondetail?: (crop: Crop) => void;
    /** "More like this": rank the dataset by similarity to this crop. Absent where the
     *  deployment does not serve semantic search. */
    onsimilar?: (crop: Crop) => void;
    /** The host overlays match or cluster chips along the top edge; the hover controls sit
     *  below them instead of under them. */
    chipsAbove?: boolean;
    /**
     * The served post-write items after an image Reprocess from the
     * expanded view (every item of that image). The host adopts them.
     */
    onreprocessed?: (items: Crop[]) => void;
  }

  let {
    crop,
    slot,
    selected = false,
    onclick,
    onacceptVlm,
    onrejectVlm,
    onslotsaved,
    ondetail,
    onsimilar,
    chipsAbove = false,
    onreprocessed,
  }: Props = $props();

  $effect(() => {
    if (crop.label_locked) void reprocessVocabularyStore.init();
  });

  const activeSlot = $derived(slot ?? subBoxSlotFor(crop, slotRegistry.all));

  let expanded = $state<boolean>(false);
  let sourceMissing = $state<SourceMissing | null>(null);
  let editorOpen = $state<boolean>(false);
  // A thumbnail that still fails after its retries leaves a neutral "No preview" tile instead of
  // a black square.
  let thumbTries = $state(0);
  let noPreview = $state(false);
  let thumbTimer: ReturnType<typeof setTimeout> | undefined;
  $effect(() => () => clearTimeout(thumbTimer));
  const thumbSrc = $derived.by(() => {
    const url = getThumbUrl(crop.thumbnail_url, tileSizeStore.cropSide());
    return url === undefined || thumbTries === 0 ? url : `${url}&retry=${thumbTries}`;
  });
  function onThumbError(e: Event): void {
    const wait = THUMB_RETRY_DELAYS_MS[thumbTries];
    if (wait !== undefined) {
      thumbTimer = setTimeout(() => (thumbTries += 1), wait);
      return;
    }
    noPreview = true;
    void fetchSourceMissing((e.currentTarget as HTMLImageElement).src).then(
      (m) => (sourceMissing = m),
    );
  }

  // Track the natural pixel size of the rendered thumbnail so we can
  // letterbox-compensate the region-ring overlay. The thumbnail is
  // served as a *non-square* JPEG (PIL `crop.thumbnail((size, size))`
  // preserves aspect ratio), but we render it inside an aspect-square
  // container with `object-contain`. That means a 200x600 tall, narrow
  // crop sits in a vertical band centered in a square cell — and a
  // ring positioned as a percentage of the *container* lands in the
  // wrong spot. We measure the natural size on load, then place the
  // ring relative to the actual rendered image rect.
  let imgNaturalW = $state<number>(0);
  let imgNaturalH = $state<number>(0);
  function onImgLoad(e: Event): void {
    const img = e.currentTarget as HTMLImageElement;
    imgNaturalW = img.naturalWidth || 0;
    imgNaturalH = img.naturalHeight || 0;
  }

  // Slot data for the active slot, read off the already-mapped crop —
  // never re-derived via readSlot() (§2.4 of the plan: a Crop's boxes
  // are BBoxNorm, not the XYXY readSlot expects).
  const slotData = $derived(slotOf(crop, activeSlot));

  // The predicate for "a human has confirmed this box" is the boolean
  // `verified` field, not a status string (see Finding C.3,
  // genericization plan §2.7 / §3.8).
  const slotVerified = $derived<boolean>(!!slotData?.lifecycle?.verified);

  const noSlot = $derived(
    activeSlot?.capabilities.lifecycle != null &&
      slotData?.lifecycle?.status === activeSlot.capabilities.lifecycle.rejectState,
  );

  // Every box to draw, already in the parent-crop frame (the server's own
  // projection, `SlotBox.parent`; a scalar-box slot's is projected once by
  // readSlot) — no second hand-rolled projection here. A multi-box slot
  // draws all of its boxes, each ringed by its served box-state tone.
  interface RingSource {
    box: BBoxNorm;
    colorClass: string;
    dashed: boolean;
  }
  const ringSources = $derived.by<RingSource[]>(() => {
    if (noSlot || !slotData) return [];
    if (slotData.subBoxes) {
      return slotData.subBoxes.flatMap((b) =>
        b.parent
          ? [
              {
                box: b.parent,
                colorClass: toneBorderClass(regionStatusesStore.boxStateTone(b.state)),
                dashed:
                  regionStatusesStore.boxStateInfo(b.state)?.dashed ??
                  (b.state === 'rejected' || b.state === 'false_positive'),
              },
            ]
          : [],
      );
    }
    return slotData.subBox?.parent
      ? [{ box: slotData.subBox.parent, colorClass: scalarRingColorClass, dashed: false }]
      : [];
  });

  // Letterbox-compensated ring rectangles (percent of the aspect-square
  // container). When natural dims aren't known yet (still loading), fall
  // back to naive container-relative placement so first paint isn't blank.
  const ringRects = $derived.by(() =>
    ringSources.map((src) => {
      const box = src.box;
      const x1 = box.cx - box.w / 2;
      const y1 = box.cy - box.h / 2;
      const w = box.w;
      const h = box.h;
      if (imgNaturalW <= 0 || imgNaturalH <= 0) {
        return {
          left: x1 * 100,
          top: y1 * 100,
          width: w * 100,
          height: h * 100,
          colorClass: src.colorClass,
          dashed: src.dashed,
        };
      }
      const aspect = imgNaturalW / imgNaturalH;
      let dispW = 1;
      let dispH = 1;
      let offX = 0;
      let offY = 0;
      if (aspect >= 1) {
        dispH = 1 / aspect;
        offY = (1 - dispH) / 2;
      } else {
        dispW = aspect;
        offX = (1 - dispW) / 2;
      }
      return {
        left: (offX + x1 * dispW) * 100,
        top: (offY + y1 * dispH) * 100,
        width: w * dispW * 100,
        height: h * dispH * 100,
        colorClass: src.colorClass,
        dashed: src.dashed,
      };
    }),
  );

  // Scalar-box slot ring color: green when a human has confirmed the box
  // (verified === true), yellow for unverified machine-suggested boxes
  // (Finding C.3, genericization plan §2.7: `verified`
  // — not any status value — is the confirmed-ring predicate).
  const scalarRingColorClass = $derived(
    slotVerified
      ? (activeSlot?.capabilities.subBox?.ring.confirmed ??
          'border-green-400 shadow-[0_0_0_1px_rgba(34,197,94,0.45)]')
      : (activeSlot?.capabilities.subBox?.ring.proposed ??
          'border-yellow-400 shadow-[0_0_0_1px_rgba(250,204,21,0.45)]'),
  );

  // Badge color + text reflect the ACTUAL source of the validated label.
  // Previously every validated crop showed a green 'human' chip — but
  // most crops in the ensemble pipeline are auto-validated by the VLM,
  // ensemble consensus, or cluster propagation; only true human labels
  // (label_source='human') get the green chip.
  const badge = $derived(
    sourceBadge(
      crop.label_source,
      // G2: class_validated, not label_validated — this badge is about
      // the class label, and label_validated also flips true on a
      // region-only validation.
      crop.class_validated,
      classSourcesStore.roleFor(crop.label_source),
      classSourcesStore.labelFor(crop.label_source),
    ),
  );

  const sourceRole = $derived(classSourcesStore.roleFor(crop.label_source));
  const hasClass = $derived(crop.class_id != null || !!crop.class_name);

  const conf = $derived(
    crop.label_confidence != null ? `${(crop.label_confidence * 100).toFixed(0)}%` : null,
  );

  // Why a crop is in or out of the size and clarity filters: the server's words for its
  // size rank in the photo and its sharpness.
  const rankClarityLabel = $derived(
    [crop.rank_label, crop.clarity_label].filter(Boolean).join(' · ') || null,
  );

  /** A dialog returns focus to the button that opened it. The grid's drag zone keeps a pressed
   *  button from taking focus, so the button takes it before the dialog opens. */
  function opening(e: MouseEvent, open: () => void): void {
    e.stopPropagation();
    (e.currentTarget as HTMLElement).focus();
    open();
  }
</script>

<!-- The card is a container, not a button: its actions are real buttons and
     buttons cannot nest. Selection is the one real control, the thumbnail
     button (Enter and Space work natively). -->
<div
  style="content-visibility:auto;contain-intrinsic-size:auto 260px"
  class="group relative flex flex-col rounded-md border bg-surface-1 text-left transition {selected
    ? 'border-accent ring-2 ring-accent/40'
    : 'border-line hover:border-line-strong'}"
>
  <div class="relative aspect-square w-full overflow-hidden rounded-t-md bg-surface-0">
    <button
      type="button"
      class="block h-full w-full focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-accent"
      aria-pressed={selected}
      data-crop-id={crop.id}
      aria-label={noPreview
        ? `Select crop ${crop.id}, no preview`
        : `Select crop ${crop.id}`}
      title="Select this crop"
      onclick={(e) => onclick?.(crop, e)}
    >
      {#if noPreview}
        <span
          class="flex h-full w-full items-center justify-center text-meta text-fg-3"
          data-testid="no-preview"
        >
          No preview
        </span>
      {:else if !sourceMissing}
        <img
          src={thumbSrc}
          alt=""
          loading="lazy"
          draggable="false"
          class="h-full w-full object-contain [-webkit-user-drag:none]"
          onload={onImgLoad}
          onerror={onThumbError}
        />
      {/if}
    </button>
    {#if sourceMissing}
      <SourceMissingBadge missing={sourceMissing} compact />
    {/if}
    {#if selected}
      <!-- Selection is not carried by colour alone. -->
      <span
        class="pointer-events-none absolute top-1/2 left-1 flex h-5 w-5 -translate-y-1/2 items-center justify-center rounded-full bg-accent-fill text-white"
        data-testid="crop-selected-mark"
        aria-hidden="true"
      >
        <Icon name="check" size={14} />
      </span>
    {/if}

    {#if noSlot}
      <span
        class="pointer-events-none absolute top-1 left-1 max-w-[40%] truncate rounded-sm border border-fg-3/60 bg-surface-3/70 px-1 py-0.5 text-caption text-fg-1"
        title="{activeSlot?.label.title ??
          'Slot'} marked as not visible by a human reviewer"
      >
        no {activeSlot?.label.singular ?? 'box'}
      </span>
    {:else if ringRects.length > 0}
      <!--
        Region rings overlaid on the thumbnail. The thumbnail is served as
        a non-square JPEG (aspect-preserved) and rendered with
        object-contain inside an aspect-square container. We have to
        letterbox-compensate the ring placement so it lands on the
        rendered image rect, not the empty letterbox bands. Math runs
        in CropCard once `<img onload>` has populated naturalWidth/Height.
        Pointer-events disabled so the ring never swallows card clicks.
      -->
      {#each ringRects as ring, i (i)}
        <div
          class="pointer-events-none absolute rounded-[2px] border {ring.colorClass} {ring.dashed
            ? 'border-dashed'
            : ''}"
          style:left="{ring.left}%"
          style:top="{ring.top}%"
          style:width="{ring.width}%"
          style:height="{ring.height}%"
          aria-hidden="true"
        ></div>
      {/each}
      <span
        class="pointer-events-none absolute top-1 left-1 max-w-[40%] truncate rounded-sm border border-accent/60 bg-accent/30 px-1 py-0.5 text-caption text-white"
      >
        {activeSlot?.label.singular ?? 'box'}
      </span>
    {/if}

    {#if conf}
      <span
        class="absolute right-1 bottom-1 rounded-sm bg-black/60 px-1.5 py-0.5 text-caption text-white tabular-nums"
      >
        {conf}
      </span>
    {/if}

    {#if rankClarityLabel}
      <span
        data-testid="rank-clarity-chip"
        class="absolute bottom-1 left-1 rounded-sm bg-black/60 px-1.5 py-0.5 text-caption text-fg-1 opacity-0 transition group-focus-within:opacity-100 group-hover:opacity-100"
        title="Size rank among the objects in its photo, and how sharp it is"
      >
        {rankClarityLabel}
      </span>
    {/if}

    <!-- One flex row for the hover controls: absolutely-positioned siblings at
         fixed right offsets overlapped (the pencil sat under "view"). -->
    <div
      class="absolute right-1 flex items-center gap-1 opacity-0 transition group-focus-within:opacity-100 group-hover:opacity-100 {chipsAbove
        ? 'top-8'
        : 'top-1'}"
      data-testid="card-hover-controls"
    >
      {#if ondetail}
        <button
          type="button"
          class="inline-flex min-h-6 touch:min-h-11 min-w-6 touch:min-w-11 items-center justify-center rounded-sm bg-black/60 px-1.5 py-0.5 text-caption text-white"
          onclick={(e) => opening(e, () => ondetail?.(crop))}
          aria-label="Show crop details"
          title="Details (provenance + metadata)"
        >
          <Icon name="info" size={14} />
        </button>
      {/if}

      {#if onsimilar}
        {@const noVector = noVectorAnywhereCopy(crop.embedding_states)}
        <button
          type="button"
          class="inline-flex min-h-6 touch:min-h-11 min-w-6 touch:min-w-11 items-center justify-center rounded-sm bg-black/60 px-1.5 py-0.5 text-caption text-white disabled:opacity-50"
          onclick={(e) => {
            e.stopPropagation();
            onsimilar?.(crop);
          }}
          disabled={noVector != null}
          aria-label="More like this"
          title={noVector
            ? `No vector to compare: ${noVector.label}. ${noVector.tooltip}`
            : 'More like this (similar crops)'}
          data-testid="crop-similar"
        >
          similar
        </button>
      {/if}

      {#if activeSlot?.capabilities.subBox?.listField != null}
        <button
          type="button"
          class="inline-flex min-h-6 touch:min-h-11 min-w-6 touch:min-w-11 items-center justify-center rounded-sm bg-black/60 px-1.5 py-0.5 text-caption text-white"
          onclick={(e) => opening(e, () => (editorOpen = true))}
          aria-label="Edit {activeSlot.label.singular}"
          title="Edit {activeSlot.label.singular}"
        >
          <Icon name="pencil" size={14} />
        </button>
      {/if}

      <button
        type="button"
        class="inline-flex min-h-6 touch:min-h-11 min-w-6 touch:min-w-11 items-center justify-center rounded-sm bg-black/60 px-1.5 py-0.5 text-caption text-white"
        onclick={(e) => opening(e, () => (expanded = true))}
        aria-label="Expand"
      >
        view
      </button>
    </div>
  </div>

  <!-- K2/K3 (visual audit 2026-09-24): the class name gets the row's
       width — the source chip is a short role code with the served label
       in its tooltip, instead of "Labeled by the VLM" squeezing the class
       to "spor…". A crop with no class_id is shown as Unlabeled with no
       "labeled by" chip at all: the backend can leave label_source set
       (e.g. an unmatched VLM answer) on a crop that has no class. -->
  <div class="flex min-w-0 items-center gap-1 px-2 py-1.5">
    {#if crop.label_locked}
      <span
        class="shrink-0 text-fg-2"
        role="img"
        title={reprocessVocabularyStore.lockText()}
        aria-label="Label locked"
        data-testid="label-locked-badge"
      >
        <Icon name="lock" size={12} />
      </span>
    {/if}
    {#each noVectorEntries(crop.embedding_states) as [space, state] (space)}
      <EmbeddingStateBadge {state} {space} compact />
    {/each}
    {#if hasClass}
      <span
        class="shrink-0 rounded-sm border px-1 py-0.5 text-caption font-medium {badge.cls}"
        title="Label source: {badge.text.replace(/ ·$/, '')}{badge.unvalidated
          ? ' — not yet validated'
          : ''}"
        data-testid="source-chip"
      >
        {sourceShortCode(sourceRole, badge.text.replace(/ ·$/, ''))}{badge.unvalidated
          ? '·'
          : ''}
      </span>
      <span
        class="min-w-0 grow truncate text-meta text-fg-1"
        title={crop.class_name ?? ''}
        data-testid="class-name"
      >
        {crop.class_name ?? `class #${crop.class_id}`}
      </span>
    {:else}
      <span
        class="min-w-0 grow truncate text-meta text-warn-text"
        data-testid="class-name"
      >
        Unlabeled
      </span>
    {/if}
    {#if hasClass && crop.class_confidence != null}
      <span
        class="shrink-0 text-caption text-fg-3 tabular-nums"
        title="{crop.class_confidence_source === 'vlm'
          ? 'VLM'
          : crop.class_confidence_source === 'model'
            ? 'Model'
            : ''} label confidence"
      >
        {(crop.class_confidence * 100).toFixed(0)}%
      </span>
    {/if}
  </div>

  <DetectorClass
    {crop}
    class="block border-t border-line px-2 py-1 text-caption text-fg-3"
  />

  {#if crop.vlm_class_empty_reason}
    <div class="border-t border-line bg-warn/5 px-2 py-1 text-caption text-warn-text">
      {vlmEmptyReasonText(crop.vlm_class_empty_reason)}
    </div>
  {:else if crop.vlm_raw_class && crop.vlm_raw_class !== crop.class_name}
    <div
      class="border-t border-line px-2 py-1 text-caption text-fg-3"
      title={crop.vlm_raw_class}
    >
      VLM said: {crop.vlm_raw_class}
    </div>
  {/if}

  {#if crop.vlm_suggested_class_id != null && !crop.class_validated}
    <div
      class="flex items-center gap-1 border-t border-line bg-warn/5 px-2 py-1 text-meta"
    >
      <span
        class="grow truncate text-warn-text"
        title={crop.vlm_suggested_class_name ?? ''}
      >
        VLM: {crop.vlm_suggested_class_name ?? '—'}
        {#if crop.vlm_confidence}
          <span class="ml-1 text-warn-text">{crop.vlm_confidence}</span>
        {/if}
      </span>
      <button
        type="button"
        class="rounded border border-success/40 bg-success/20 px-1 text-success-text hover:bg-success/30"
        onclick={(e) => {
          e.stopPropagation();
          onacceptVlm?.(crop);
        }}
        aria-label="Accept VLM suggestion"
      >
        <Icon name="check" size={14} />
      </button>
      <button
        type="button"
        class="rounded border border-danger/40 bg-danger/20 px-1 text-danger-text hover:bg-danger/30"
        onclick={(e) => {
          e.stopPropagation();
          onrejectVlm?.(crop);
        }}
        aria-label="Reject VLM suggestion"
      >
        <Icon name="x" size={14} />
      </button>
    </div>
  {:else if crop.vlm_suggested_class_name && !crop.class_validated}
    <div
      class="border-t border-line bg-warn/5 px-2 py-1 text-meta text-warn-text"
      title="The VLM proposed a class that isn't in the registry yet"
    >
      VLM suggests new class: {crop.vlm_suggested_class_name}
    </div>
  {/if}

  {#if crop.assist}
    <div class="border-t border-line px-2 py-1" data-testid="card-assist">
      <AssistSuggestions assist={crop.assist} className={crop.class_name} />
    </div>
  {/if}
</div>

{#if editorOpen && activeSlot}
  <SlotBboxEditor
    {crop}
    slot={activeSlot}
    onclose={() => (editorOpen = false)}
    onsave={(item) => {
      editorOpen = false;
      onslotsaved?.(crop.id, item);
    }}
  />
{/if}

{#if expanded}
  <!-- Escape closes it and is stopped here so a page-level Esc (clear selection
       on /clusters/[id]) does not also fire; focus moves in and returns to
       "view" on close (trapFocus). -->
  <Modal
    label="Source image"
    onclose={() => (expanded = false)}
    onkeydown={(e) => {
      if (e.key === 'Escape') e.stopPropagation();
    }}
    layer="top"
    scrim="bg-black/80"
    panelClass="max-h-full max-w-6xl"
  >
    <div class="mb-1 flex justify-end">
      <Button
        variant="ghost"
        size="sm"
        icon="x"
        aria-label="Close"
        title="Close"
        onclick={() => (expanded = false)}
      />
    </div>
    {#if crop.image_id}
      <SourceImageOverlay
        imageId={crop.image_id}
        selectedCropId={crop.id}
        class="max-h-[85vh] max-w-full rounded-md border border-line-strong"
      />
      <div class="mt-2 flex justify-end" data-testid="card-reprocess-image">
        <ReprocessControl
          target={{ kind: 'image', imageId: crop.image_id }}
          buttonLabel="Reprocess image…"
          onadopt={(items) => onreprocessed?.(items)}
        />
      </div>
    {/if}
  </Modal>
{/if}
