<script lang="ts">
  import type { Crop } from '$lib/types';
  import ProvenanceChip from './ProvenanceChip.svelte';
  import ConfirmationChip from './labelConfirmation/ConfirmationChip.svelte';
  import DetectorClass from './labelConfirmation/DetectorClass.svelte';
  import VlmProvenanceRows from './provenance/VlmProvenanceRows.svelte';
  import ImportProvenanceRows from './provenance/ImportProvenanceRows.svelte';
  import CombineOriginRows from './provenance/CombineOriginRows.svelte';
  import VideoStillRows from './provenance/VideoStillRows.svelte';
  import OpenVocabProvenanceRows from './provenance/OpenVocabProvenanceRows.svelte';
  import EmbeddingRows from './provenance/EmbeddingRows.svelte';
  import ReprocessControl from './datasets/ReprocessControl.svelte';
  import AssistRunDialog from './assistRun/AssistRunDialog.svelte';
  import Menu, { type MenuItem } from '$components/ui/Menu.svelte';
  import { AssistRunController } from '$lib/assistRun/assistRunController.svelte';
  import AssistSuggestions from './assistRun/AssistSuggestions.svelte';
  import CropMetaSlots from '$components/cropMeta/CropMetaSlots.svelte';
  import CropItemText from '$components/cropMeta/CropItemText.svelte';
  import CropHistoryBlock from '$components/cropMeta/CropHistoryBlock.svelte';
  import CropSourceContext from '$components/cropMeta/CropSourceContext.svelte';
  import { createCropMetaLoader } from '$lib/cropMeta/cropMetaLoader.svelte';
  import { pct } from '$lib/cropMeta/pct';
  import type { PaneRejection } from '$lib/review/paneRejection';
  import { getCrop } from '$lib/api_cropRead';
  import { apiErrorText } from '$lib/api_errors';
  import { classSourcesStore } from '$stores/classSources.svelte';
  import { toastStore } from '$stores/toast.svelte';
  import { humanizeId } from '$lib/humanizeId';
  import { formatInstant } from '$lib/format/date';

  interface Props {
    crop: Crop;
    /** Beside the Review pane, which already shows the class, label source, scores, VLM answer,
     *  assist suggestions and the source image: leave those out here, so each fact shows once. */
    embedded?: boolean;
    /** The rejection the Review pane shows beside this panel: its row is left out here too. */
    paneRejection?: PaneRejection | null;
    /** The served post-write crop after a Reprocess, for the host to
     *  adopt in place of `crop`. */
    onreprocessed?: (crop: Crop) => void;
    /** A sibling thumbnail was clicked: the host opens that item. */
    onopencrop?: (crop: Crop) => void;
  }

  let {
    crop,
    embedded = false,
    paneRejection = null,
    onreprocessed,
    onopencrop,
  }: Props = $props();

  // An assist run may have written suggestions on this crop; adopt the served item.
  async function adoptAfterAssist(): Promise<void> {
    try {
      onreprocessed?.(await getCrop(crop.id));
    } catch (e) {
      toastStore.error(`Could not reload the crop: ${apiErrorText(e)}`);
    }
  }

  const vlmConf = $derived<string | null>(crop.vlm_confidence ?? null);
  const classSource = $derived<string | null>(crop.class_source ?? null);
  // DQ-M8: served role, not a hardcoded string match against class_source
  // — the catalog (GET {API_PREFIX}/class_sources, classSourcesStore) is
  // the deployment's actual vocabulary (sourceBadge.ts uses the same
  // role.startsWith('vlm') check for the label-source badge).
  const isVlmSourced = $derived(
    (classSourcesStore.roleFor(classSource) ?? '').startsWith('vlm'),
  );

  // Served verbatim, never inferred client-side: 'vlm' | 'model' | null.
  const classConfidenceSourceLabel = $derived<string>(
    crop.class_confidence_source === 'vlm'
      ? 'VLM'
      : crop.class_confidence_source === 'model'
        ? 'Model'
        : '',
  );

  // Assist and Reprocess are rare: one More menu holds them, each with its own dialog.
  const assist = new AssistRunController();
  let reprocess = $state<ReturnType<typeof ReprocessControl> | null>(null);
  const moreItems = $derived<MenuItem[]>([
    {
      id: 'assist',
      label: 'Assist…',
      onselect: () =>
        assist.open({
          title: 'This crop',
          selected: { kind: 'crops', crop_ids: [crop.id] },
        }),
    },
    ...(reprocess?.isAvailable() === true
      ? [
          {
            id: 'reprocess',
            label: 'Reprocess…',
            onselect: () => void reprocess?.openFlow(),
          },
        ]
      : []),
  ]);

  // History and source image context: lazy, fetched once per crop.id,
  // never blocking the rest of the panel from rendering.
  const loader = createCropMetaLoader(() => crop);
</script>

{#if crop.class_excluded}
  <div
    class="mb-3 rounded border border-warn/40 bg-warn/10 px-2 py-1.5 text-meta text-warn-text"
  >
    <span class="font-medium">Ignored</span>
    {#if crop.excluded_reason}
      <span class="ml-1 text-warn-text">({crop.excluded_reason})</span>
    {/if}
    {#if crop.excluded_at}
      <span class="ml-1 text-warn-text tabular-nums" title={crop.excluded_at}>
        {formatInstant(crop.excluded_at)}
      </span>
    {/if}
  </div>
{/if}

<dl class="grid grid-cols-[auto_minmax(0,1fr)] gap-x-3 gap-y-1 text-meta">
  {#if !embedded}
    <dt class="text-fg-3">Class</dt>
    <dd class="text-fg-1">
      <!-- R6 (visual audit 2026-09-24): a class-less crop read
         "Class (vlm_new_class_pending)" with a blank name and a raw id. -->
      {#if crop.class_name}
        {crop.class_name}
      {:else}
        <span class="italic text-fg-3">no class yet</span>
      {/if}
      {#if classSource}
        <span class="ml-1 text-fg-3" title={classSource}>
          ({classSourcesStore.labelFor(classSource)})
        </span>
      {/if}
    </dd>

    <dt class="text-fg-3">Label source</dt>
    <dd class="text-fg-1">
      {crop.label_source ?? '—'}
      <ConfirmationChip source={crop.class_source} validated={crop.class_validated} />
      {#if crop.class_validated}
        <span
          class="ml-1 rounded border border-success/40 bg-success/15 px-1 text-caption text-success-text"
        >
          validated
        </span>
      {/if}
    </dd>

    <!-- DQ-M8: `label_confidence`
       (wire `confidence`) is the classifier-detector score on EVERY row,
       including ones the VLM labeled — never the VLM's own confidence.
       Calling it plain "Confidence" next to a VLM-sourced label reads as
       the VLM's certainty (the design doc's repro: "Confidence 94.6%"
       under "Current label widget_a (vlm)"). Label it for what it is
       whenever the class came from the VLM, and show the VLM's own
       categorical confidence (`vlm_confidence`, served separately) as
       its own row instead of folding it in as a same-row detail. -->
    <dt class="text-fg-3">{isVlmSourced ? 'Detector score' : 'Confidence'}</dt>
    <dd class="tabular-nums">{pct(crop.label_confidence)}</dd>

    {#if isVlmSourced && crop.detector_class_name}
      <dt class="text-fg-3">Detector class</dt>
      <dd class="text-fg-1"><DetectorClass {crop} bare /></dd>
    {/if}

    {#if vlmConf}
      <dt class="text-fg-3">VLM confidence</dt>
      <dd class="text-fg-1 tabular-nums">{vlmConf}</dd>
    {/if}
  {/if}

  <!-- Per-feature provenance rows (VLM, import/lock, open
       vocabulary, combine origin, embedding state): each
       component renders its own <dt>/<dd> pairs or nothing. -->
  <VlmProvenanceRows {crop} />
  <ImportProvenanceRows {crop} />
  <OpenVocabProvenanceRows {crop} />
  <CombineOriginRows {crop} />
  <VideoStillRows {crop} />
  <EmbeddingRows {crop} />

  <!-- dq-queues cutover (2026-09-24): `class_confidence` is the served
       confidence of whoever set the LABEL (VLM categorical mapped to a
       number, or the classifier's own score) — distinct from
       `label_confidence` above, which is always the detector score. Null
       for human labels, so this row is omitted then. -->
  {#if !embedded && crop.class_confidence != null}
    <dt class="text-fg-3">Label confidence</dt>
    <dd class="text-fg-1 tabular-nums">
      {classConfidenceSourceLabel}
      {pct(crop.class_confidence)}
    </dd>
  {/if}

  {#if !embedded && crop.vlm_raw_class}
    <dt class="text-fg-3">VLM said</dt>
    <dd class="text-fg-2">{crop.vlm_raw_class}</dd>
  {/if}

  {#if !embedded && crop.assist}
    <dt class="text-fg-3">Assist</dt>
    <dd data-testid="meta-assist">
      <AssistSuggestions assist={crop.assist} className={crop.class_name} />
    </dd>
  {/if}

  {#if !embedded && crop.vlm_class_empty_reason}
    <dt class="text-fg-3">VLM empty reason</dt>
    <dd class="text-warn-text" title={crop.vlm_class_empty_reason}>
      {humanizeId(crop.vlm_class_empty_reason)}
    </dd>
  {/if}

  {#if crop.vlm_suggested_class_id != null}
    <dt class="text-fg-3">VLM proposed</dt>
    <dd class="text-warn-text">
      {crop.vlm_suggested_class_name ?? '—'}
      {#if crop.vlm_confidence}
        <span class="ml-1 text-warn-text tabular-nums">{crop.vlm_confidence}</span>
      {/if}
    </dd>
  {/if}

  <dt class="text-fg-3">Cluster</dt>
  <dd class="text-fg-1 tabular-nums">
    {#if crop.cluster}
      <code title={crop.cluster.uid ?? crop.cluster.partition_id}>
        {crop.cluster.uid ? crop.cluster.uid.slice(0, 8) : '—'}
      </code>
      {#if crop.cluster.score != null}
        <span class="ml-1 text-fg-3">score {pct(crop.cluster.score)}</span>
      {/if}
    {:else}
      —
    {/if}
  </dd>

  {#if crop.near_dup_group_id}
    <dt class="text-fg-3">Near-duplicates</dt>
    <dd class="text-fg-1 tabular-nums" data-testid="meta-near-dup">
      {crop.near_dup_group_size ?? '?'} in group{crop.near_dup_is_representative
        ? ', representative'
        : ''}
    </dd>
  {/if}

  {#if crop.classifier_class_name}
    <dt class="text-fg-3">Classifier suggests</dt>
    <dd class="text-fg-2" data-testid="meta-classifier">
      {crop.classifier_class_name}
      <span class="ml-1 text-fg-3 tabular-nums">{pct(crop.classifier_confidence)}</span>
    </dd>
  {/if}

  {#if crop.class_detector}
    <dt class="text-fg-3">Class detector</dt>
    <dd>
      <ProvenanceChip
        detector={crop.class_detector}
        version={crop.class_detector_version}
      />
    </dd>
  {/if}

  {#if crop.class_labeled_at}
    <dt class="text-fg-3">Labeled at</dt>
    <!-- p6 (2026-09-24 interactive pass): the ISO timestamp has no
         whitespace to wrap on, so it overflowed the fixed-width panel and
         got visually clipped ("…+00:0") instead of wrapping. -->
    <dd class="text-fg-2 tabular-nums" title={crop.class_labeled_at}>
      {formatInstant(crop.class_labeled_at)}
    </dd>
  {/if}

  {#if crop.class_labeler}
    <dt class="text-fg-3">Labeler</dt>
    <dd class="text-fg-2">{crop.class_labeler}</dd>
  {/if}
</dl>

<div class="mt-2 flex items-center gap-2">
  <Menu label="More" items={moreItems} triggerTestid="crop-meta-more" />
</div>
<AssistRunDialog ctl={assist} onclosed={() => void adoptAfterAssist()} />
<ReprocessControl
  bind:this={reprocess}
  hideButton
  target={{ kind: 'crop', cropId: crop.id }}
  onadopt={(crops) => {
    const updated = crops.find((c) => c.id === crop.id);
    if (updated) onreprocessed?.(updated);
  }}
/>

<CropMetaSlots {crop} {paneRejection} />

<CropItemText {crop} />

<CropHistoryBlock
  historyEntries={loader.historyEntries}
  historyError={loader.historyError}
  historyLoading={loader.historyLoading}
/>

<CropSourceContext {crop} {loader} {onopencrop} showImage={!embedded} />
