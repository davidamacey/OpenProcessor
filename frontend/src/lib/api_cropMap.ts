/**
 * The raw item wire (`RawCrop`, `RAW_CROP_KEYS`) and its mapping onto the
 * labeler's `Crop`. A leaf: imports no other `api*` module.
 */
import type { ClusterRef } from '$contracts/ts/itemWire';
import type { ItemProvenanceFields } from '$lib/types_itemProvenance';
import type { Crop, ItemTextLine } from '$lib/types';
import { mapCropSlots } from '$lib/annotations/cropSlots';
import type { XYXY } from '$lib/annotations/types';
import type { ItemAssist } from '$lib/types_assist';

/** Convert API's [x1, y1, x2, y2] to the labeler's BBoxNorm {cx, cy, w, h}. */
function xyxyToBBoxNorm(bb: number[]): import('$lib/types').BBoxNorm {
  const [x1 = 0, y1 = 0, x2 = 0, y2 = 0] = bb;
  return {
    cx: (x1 + x2) / 2,
    cy: (y1 + y2) / 2,
    w: Math.max(0, x2 - x1),
    h: Math.max(0, y2 - y1),
  };
}

/** Raw crop shape from the {API_PREFIX}/crops API. */
export type RawCrop = ItemProvenanceFields & {
  crop_id: string;
  image_id?: string;
  bbox_norm: number[];
  class_id?: number | null;
  class_name?: string | null;
  class_source?: string;
  confidence?: number;
  /** Confidence of whoever set the label: VLM high/medium/low map to
   *  0.92/0.70/0.40, classifier labels carry their own score, human
   *  labels are null (dq-queues cutover, 2026-09-24). Distinct from
   *  `confidence`, which is always the detector/classifier score. */
  class_confidence?: number | null;
  /** `'vlm' | 'model' | null` — which pipeline set `class_confidence`. */
  class_confidence_source?: string | null;
  /** The VLM's verbatim class answer, even when it didn't match a
   *  registry class or wasn't auto-applied. */
  vlm_raw_class?: string | null;
  vlm_class_attempted_at?: string | null;
  /** `no_answer | no_match | invalid_index | unparseable | refused | null`. */
  vlm_class_empty_reason?: string | null;
  /** The item's cluster in the serving partition (`ClusterRef`); null when it has none. */
  cluster?: ClusterRef | null;
  label_validated?: boolean;
  /** G2: the class-label-specific validation flag. `label_validated` is
   *  `class_validated OR region_validated` server-side and over-reports
   *  a validated class. */
  class_validated?: boolean;
  label_source?: string;
  class_detector?: string | null;
  class_detector_version?: string | null;
  class_labeled_at?: string | null;
  class_labeler?: string | null;
  /** Ingest source tag. */
  source?: string | null;
  test_holdout?: boolean;
  crop_rank_in_image?: number | null;
  crop_area_norm?: number | null;
  blur_lap_ratio?: number | null;
  clarity_label?: 'soft' | 'clear' | 'sharp' | null;
  rank_label?: string | null;
  classifier_raw_confidence?: number | null;
  proposal_name?: string | null;
  detector_class_name?: string | null;
  /** Accuracy audit state: drawn into a sample, the machine label it carried
   *  when drawn, and the verdict once a human labeled it. */
  audit_sample?: boolean | null;
  audit_label_name?: string | null;
  audit_label_source?: string | null;
  audit_outcome?: string | null;
  audit_human_name?: string | null;
  detector_class_id?: number | null;
  detector_confidence?: number | null;
  classifier_class_name?: string | null;
  classifier_confidence?: number | null;
  vlm_confidence?: string | null;
  vlm_proposed_class_id?: number | null;
  vlm_proposed_class_name?: string | null;
  /** The backend's confirmable suggestion — served on every crop-shaped
   *  item (item 11, 2026-09-24), not just review-queue rows. */
  proposed_class_id?: number | null;
  proposed_class_name?: string | null;
  display_name?: string;
  display_name_kind?: 'class' | 'proposed' | 'detector' | 'none';
  // Curation scores (Phase 3, curation strategy plan §4).
  // Optional/forward-tolerant: an un-backfilled pool just omits these.
  mistakenness_score?: number | null;
  mistakenness_method?: string | null;
  mistakenness_version?: string | null;
  mistakenness_scored_at?: string | null;
  // F8 D1 (OpenProcessor 51b05d7): the probe's opinion on this item.
  probe_disagreement?: boolean | null;
  probe_in_scope?: boolean | null;
  probe_model_version?: string | null;
  // OpenProcessor main 8990ede: server-computed actionability, folding
  // in scope + disagreement + the server's own confidence threshold.
  probe_actionable?: boolean | null;
  thumbnail_url?: string;
  preview_url?: string;
  updated_at?: string;
  class_excluded?: boolean;
  excluded_reason?: string | null;
  excluded_at?: string | null;
  item_text_lines?: unknown;
  // VLM item provenance (`ItemDoc`); served on every item, a missing key maps to null.
  vlm_endpoint?: string | null;
  vlm_model?: string | null;
  vlm_prompt_pack?: string | null;
  // Near-duplicate group of the item (untyped in the contract: a lineage id when grouped).
  near_dup_group_id?: unknown;
  source_prompt?: string | null;
  open_vocab_set?: string | null;
  open_vocab_revision?: number | null;
  mask_polygon?: number[][] | null;
  keypoints?: number[][] | null;
  obb_corners?: number[][] | null;
  region_gate_skip?: string | null;
  /** The newest assist run's suggestions (attributes, the VLM's class answer). */
  assist?: ItemAssist | null;
  geometry_revision?: number;
  geometry_source?: 'detector' | 'human' | 'import';
  geometry_locked?: boolean;
  lock_label?: string | null;
};

/**
 * Every key `RawCrop` declares, as a runtime value. `src/lib/test/makeItem.ts`
 * builds a fixture from it that can't silently miss a field, and
 * `src/lib/contract/wireKeys.test.ts` checks it against the backend's
 * vendored item-wire key list. The `satisfies` + exhaustiveness check below
 * makes an added or removed `RawCrop` key a compile error here.
 */
export const RAW_CROP_KEYS = [
  'crop_id',
  'image_id',
  'bbox_norm',
  'class_id',
  'class_name',
  'class_source',
  'confidence',
  'class_confidence',
  'class_confidence_source',
  'vlm_raw_class',
  'vlm_class_attempted_at',
  'vlm_class_empty_reason',
  'cluster',
  'label_validated',
  'class_validated',
  'label_source',
  'class_detector',
  'class_detector_version',
  'class_labeled_at',
  'class_labeler',
  'source',
  'test_holdout',
  'crop_rank_in_image',
  'crop_area_norm',
  'blur_lap_ratio',
  'clarity_label',
  'rank_label',
  'classifier_raw_confidence',
  'proposal_name',
  'detector_class_name',
  'audit_sample',
  'audit_label_name',
  'audit_label_source',
  'audit_outcome',
  'audit_human_name',
  'detector_class_id',
  'detector_confidence',
  'classifier_class_name',
  'classifier_confidence',
  'vlm_confidence',
  'vlm_proposed_class_id',
  'vlm_proposed_class_name',
  'proposed_class_id',
  'proposed_class_name',
  'display_name',
  'display_name_kind',
  'mistakenness_score',
  'mistakenness_method',
  'mistakenness_version',
  'mistakenness_scored_at',
  'probe_disagreement',
  'probe_in_scope',
  'probe_model_version',
  'probe_actionable',
  'thumbnail_url',
  'preview_url',
  'updated_at',
  'class_excluded',
  'excluded_reason',
  'excluded_at',
  'item_text_lines',
  'vlm_endpoint',
  'vlm_model',
  'vlm_prompt_pack',
  'label_locked',
  'import_ids',
  'dataset_split',
  'imported_at',
  'proposed_by_import',
  'on_negative_frame',
  'import_standalone_region',
  'proposal_chain',
  'origin_project',
  'origin_item_id',
  'origin_image_id',
  'origin_split',
  'origin_t_s',
  'combine_conflict',
  'combine_conflict_origins',
  'combine_merged_origins',
  'embedding_states',
  'near_dup_group_id',
  'near_dup_group_size',
  'near_dup_is_representative',
  'source_prompt',
  'open_vocab_set',
  'open_vocab_revision',
  'mask_polygon',
  'keypoints',
  'obb_corners',
  'region_gate_skip',
  'assist',
  'geometry_revision',
  'geometry_source',
  'geometry_locked',
  'lock_label',
] as const satisfies readonly (keyof RawCrop)[];
// Compile error if RAW_CROP_KEYS drops (or never gains) a RawCrop key.
type _RawCropKeysExhaustive =
  Exclude<keyof RawCrop, (typeof RAW_CROP_KEYS)[number]> extends never
    ? true
    : [
        'RAW_CROP_KEYS is missing',
        Exclude<keyof RawCrop, (typeof RAW_CROP_KEYS)[number]>,
      ];
true satisfies _RawCropKeysExhaustive;

/** Parses the wire `ItemTextLine[]` tolerantly — a malformed/absent entry
 *  is dropped rather than throwing, since this is OCR output the backend
 *  may not have backfilled for every item. */
function asItemTextLines(v: unknown): ItemTextLine[] {
  if (!Array.isArray(v)) return [];
  const out: ItemTextLine[] = [];
  for (const raw of v) {
    if (typeof raw !== 'object' || raw === null) continue;
    const r = raw as Record<string, unknown>;
    out.push({
      text: typeof r.text === 'string' ? r.text : null,
      confidence: typeof r.confidence === 'number' ? r.confidence : null,
      box_norm: Array.isArray(r.box_norm) ? (r.box_norm as number[]) : null,
      rel_height: typeof r.rel_height === 'number' ? r.rel_height : null,
    });
  }
  return out;
}

/** A served string list, tolerantly: anything else (absent, null) is `[]`. */
function asStringArray(v: unknown): string[] {
  return Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string') : [];
}

/** The audit-sample fields of a served crop. */
function mapCropAudit(c: RawCrop) {
  return {
    audit_sample: c.audit_sample ?? null,
    audit_label_name: c.audit_label_name ?? null,
    audit_label_source: c.audit_label_source ?? null,
    audit_outcome: c.audit_outcome ?? null,
    audit_human_name: c.audit_human_name ?? null,
  } satisfies Partial<Crop>;
}

/** The mistakenness and probe fields of a served crop. */
function mapCropScores(c: RawCrop) {
  return {
    mistakenness_score: c.mistakenness_score ?? null,
    mistakenness_method: c.mistakenness_method ?? null,
    mistakenness_version: c.mistakenness_version ?? null,
    mistakenness_scored_at: c.mistakenness_scored_at ?? null,
    probe_disagreement: c.probe_disagreement ?? null,
    probe_in_scope: c.probe_in_scope ?? null,
    probe_model_version: c.probe_model_version ?? null,
    probe_actionable: c.probe_actionable ?? null,
  } satisfies Partial<Crop>;
}

/** The served words for a crop's size rank and sharpness. */
function mapCropLabels(c: RawCrop) {
  return {
    clarity_label: c.clarity_label ?? null,
    rank_label: c.rank_label ?? null,
  } satisfies Partial<Crop>;
}

/** The box-edit revision and lock of a served crop. */
function mapCropGeometry(c: RawCrop) {
  return {
    geometry_revision: c.geometry_revision ?? 0,
    geometry_source: c.geometry_source ?? 'detector',
    geometry_locked: !!c.geometry_locked,
    lock_label: c.lock_label ?? null,
  } satisfies Partial<Crop>;
}

/** Where a combined crop came from. */
function mapCropOrigin(c: RawCrop) {
  return {
    origin_project: c.origin_project ?? null,
    origin_item_id: c.origin_item_id ?? null,
    origin_image_id: c.origin_image_id ?? null,
    origin_split: c.origin_split ?? null,
    origin_t_s: c.origin_t_s ?? null,
  } satisfies Partial<Crop>;
}

/** The class label and who set it. */
function mapCropClass(c: RawCrop) {
  return {
    class_id: c.class_id ?? null,
    class_name: c.class_name ?? null,
    class_source: c.class_source ?? null,
    label_source: c.label_source || 'unknown',
    label_validated: !!c.label_validated,
    class_validated: !!c.class_validated,
    label_confidence: c.confidence ?? null,
    class_confidence: c.class_confidence ?? null,
    class_confidence_source: c.class_confidence_source ?? null,
    class_detector: c.class_detector ?? null,
    class_detector_version: c.class_detector_version ?? null,
    class_labeled_at: c.class_labeled_at ?? null,
    class_labeler: c.class_labeler ?? null,
  } satisfies Partial<Crop>;
}

/** The detector's answer and the backend's confirmable suggestions. */
function mapCropSuggestions(c: RawCrop) {
  return {
    detector_class_name: c.detector_class_name ?? null,
    detector_class_id: c.detector_class_id ?? null,
    detector_confidence: c.detector_confidence ?? null,
    classifier_class_name: c.classifier_class_name ?? null,
    classifier_confidence: c.classifier_confidence ?? null,
    proposed_class_id: c.proposed_class_id ?? null,
    proposed_class_name: c.proposed_class_name ?? null,
    proposal_name: c.proposal_name ?? null,
    display_name: c.display_name ?? '',
    display_name_kind: c.display_name_kind ?? 'none',
    classifier_raw_confidence: c.classifier_raw_confidence ?? null,
  } satisfies Partial<Crop>;
}

/** The VLM's answers and provenance. */
function mapCropVlm(c: RawCrop) {
  return {
    vlm_raw_class: c.vlm_raw_class ?? null,
    vlm_class_attempted_at: c.vlm_class_attempted_at ?? null,
    vlm_class_empty_reason: c.vlm_class_empty_reason ?? null,
    vlm_confidence: c.vlm_confidence ?? null,
    vlm_suggested_class_id: c.vlm_proposed_class_id ?? null,
    vlm_suggested_class_name: c.vlm_proposed_class_name ?? null,
    vlm_endpoint: c.vlm_endpoint ?? null,
    vlm_model: c.vlm_model ?? null,
    vlm_prompt_pack: c.vlm_prompt_pack ?? null,
  } satisfies Partial<Crop>;
}

/** Crop size and sharpness measurements, the holdout flag and exclusion. */
function mapCropMeasures(c: RawCrop) {
  return {
    test_holdout: !!c.test_holdout,
    crop_rank_in_image: c.crop_rank_in_image ?? null,
    crop_area_norm: c.crop_area_norm ?? null,
    blur_lap_ratio: c.blur_lap_ratio ?? null,
    class_excluded: !!c.class_excluded,
    excluded_reason: c.excluded_reason ?? null,
    excluded_at: c.excluded_at ?? null,
  } satisfies Partial<Crop>;
}

/** The import and combine lineage of a served crop. */
function mapCropImport(c: RawCrop) {
  return {
    label_locked: !!c.label_locked,
    import_ids: asStringArray(c.import_ids),
    dataset_split: c.dataset_split ?? null,
    imported_at: c.imported_at ?? null,
    proposed_by_import: c.proposed_by_import ?? null,
    on_negative_frame: !!c.on_negative_frame,
    import_standalone_region: !!c.import_standalone_region,
    proposal_chain: asStringArray(c.proposal_chain),
    combine_conflict: !!c.combine_conflict,
    combine_conflict_origins: asStringArray(c.combine_conflict_origins),
    combine_merged_origins: asStringArray(c.combine_merged_origins),
  } satisfies Partial<Crop>;
}

/** Near-duplicate group, open-vocabulary and region-proposal fields. */
function mapCropGrouping(c: RawCrop) {
  return {
    near_dup_group_id:
      typeof c.near_dup_group_id === 'string' ? c.near_dup_group_id : null,
    near_dup_group_size: c.near_dup_group_size ?? null,
    near_dup_is_representative: c.near_dup_is_representative ?? null,
    source_prompt: c.source_prompt ?? null,
    open_vocab_set: c.open_vocab_set ?? null,
    open_vocab_revision: c.open_vocab_revision ?? null,
    mask_polygon: c.mask_polygon ?? null,
    keypoints: c.keypoints ?? null,
    obb_corners: c.obb_corners ?? null,
    region_gate_skip: c.region_gate_skip ?? null,
  } satisfies Partial<Crop>;
}

export function mapRawCrop(c: RawCrop): Crop {
  const bb = c.bbox_norm ?? [0, 0, 0, 0];
  return {
    id: c.crop_id,
    image_id: c.image_id || undefined,
    bbox_norm: xyxyToBBoxNorm(bb),
    ...mapCropClass(c),
    ...mapCropSuggestions(c),
    ...mapCropAudit(c),
    ...mapCropVlm(c),
    ...mapCropMeasures(c),
    cluster: c.cluster ?? null,
    source: c.source ?? null,
    thumbnail_url: c.thumbnail_url,
    preview_url: c.preview_url,
    item_text_lines: asItemTextLines(c.item_text_lines),
    embedding_states: c.embedding_states ?? {},
    ...mapCropImport(c),
    ...mapCropScores(c),
    ...mapCropGeometry(c),
    ...mapCropLabels(c),
    ...mapCropOrigin(c),
    ...mapCropGrouping(c),
    assist: c.assist ?? null,
    slots: mapCropSlots(c as unknown as Record<string, unknown>, bb as XYXY),
    // Preserve server-side updated_at — overriding it client-side breaks
    // ordering and lets the same crop key appear twice in keyed each blocks
    // (Svelte each_key_duplicate).
    updated_at: typeof c.updated_at === 'string' ? c.updated_at : '',
  };
}
