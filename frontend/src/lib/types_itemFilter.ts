/**
 * The shared item filter (OpenProcessor v0.4.0): the enum vocabularies,
 * the query-parameter form every list/stats route accepts, and the
 * `ItemFilter` / `ItemSelection` body schemas `selection` and
 * `export/yolo item_filter` take. Owned by track C after the v0.4.0
 * Step 0 prelude (v0.4.0 backend deltas plan).
 *
 * Pinned to the vendored OpenAPI by
 * `src/lib/contract/itemFilterContract.test.ts`. The backend serves no
 * vocabulary for these enums, so the const arrays are the contract's.
 */
import type { GeoBox } from '$lib/types_map';

/** `ItemDoc.embedding_state`. */
export const EMBEDDING_STATES = [
  'embedded',
  'not_selected',
  'deferred',
  'failed',
] as const;
export type EmbeddingState = (typeof EMBEDDING_STATES)[number];

/** `ItemFilter.origin`: which actor produced the item. */
export const ITEM_ORIGINS = ['detector', 'sam3', 'human', 'import', 'drawn'] as const;
export type ItemOrigin = (typeof ITEM_ORIGINS)[number];

/** `ItemFilter.review_status`. */
export const REVIEW_STATUSES = ['pending', 'validated', 'dismissed', 'excluded'] as const;
export type ReviewStatus = (typeof REVIEW_STATUSES)[number];

/** `ItemFilter.audit_outcome`: who was right on an audited crop a person labelled. */
export const AUDIT_OUTCOMES = [
  'agree',
  'detector_wrong',
  'vlm_wrong',
  'both_wrong',
] as const;
export type AuditOutcome = (typeof AUDIT_OUTCOMES)[number];

/** `ItemFilter.region_text_match`: how a box-text search matches. */
export const TEXT_MATCHES = ['exact', 'fuzzy', 'fragment'] as const;
export type TextMatch = (typeof TEXT_MATCHES)[number];

/** `ItemSelection.sample` / `ReprocessTargets.sample`. */
export const SELECTION_SAMPLES = ['random', 'largest'] as const;
export type SelectionSample = (typeof SELECTION_SAMPLES)[number];

/**
 * The shared filter as query parameters (`GET /crops` and the other list
 * and stats routes). Array values are sent as repeated keys by `qs()`.
 * `null` / `undefined` scalars are omitted. `open_vocab_set` /
 * `source_prompt` are declared on `GET /crops` only.
 */
export interface ItemFilterQuery {
  class_name?: string[];
  exclude_class_name?: string[];
  conf_min?: number | null;
  conf_max?: number | null;
  min_area?: number | null;
  max_area?: number | null;
  max_rank?: number | null;
  min_box_sharpness?: number | null;
  max_box_exposure?: number | null;
  face_eyes?: 'open' | 'closed' | null;
  face_smiling?: boolean | null;
  min_face_sharpness?: number | null;
  origin?: ItemOrigin[];
  embedding_state?: EmbeddingState[];
  review_status?: ReviewStatus[];
  audit_outcome?: AuditOutcome[];
  open_vocab_set?: string;
  source_prompt?: string;
  import_id?: string;
  /** Capture day (ISO 8601), inclusive; UTC capture time, else wall-clock time. */
  taken_from?: string | null;
  taken_to?: string | null;
  /** Only items on these images (at most 200). */
  image_id?: string[];
  /** Items in these clusters (OR; at most 200). */
  cluster_uid?: string[];
  /** `west,south,east,north` in degrees; west > east crosses the antimeridian. */
  geo_bbox?: string;
  /** `lon,lat;lon,lat;...`, 3 to 64 vertices. */
  geo_polygon?: string;
  has_location?: boolean;
  /** `x1,y1,x2,y2` over the Embedding scatter; an inverted box is a 422. */
  viz_box?: string;
  near_dup_group?: string;
  region_text_match?: TextMatch;
  /** Items whose box came from one of these detectors (served ids; OR). */
  detector_id?: string[];
  /** true: what an export writes; false: objects with a class left out by exclusion or by a
   *  switched-off detector. */
  in_training_set?: boolean;
  /** Excluded objects given one of these reasons (OR); read with `include_excluded`. */
  excluded_reason?: string[];
}

/** `ItemFilter` (request body schema). */
export interface ItemFilter {
  class_id?: number | null;
  class_names?: string[];
  class_source?: string | null;
  classifier_conf_lt?: number | null;
  cluster_uids?: string[];
  geo_bbox?: GeoBox | null;
  geo_polygon?: [number, number][] | null;
  has_location?: boolean | null;
  viz_box?: [number, number, number, number] | null;
  near_dup_group?: string | null;
  /** Audited crops by who was right, repeatable (OR). */
  audit_outcome?: AuditOutcome[];
  conf_max?: number | null;
  conf_min?: number | null;
  dataset_split?: string | null;
  detector_class_names?: string[];
  detector_conf_max?: number | null;
  detector_conf_min?: number | null;
  embedding_state?: EmbeddingState[];
  exclude_class_names?: string[];
  has_pose?: boolean | null;
  image_ids?: string[];
  import_id?: string | null;
  item_text?: string | null;
  label_source?: string | null;
  label_validated?: boolean | null;
  max_area?: number | null;
  max_rank?: number | null;
  min_area?: number | null;
  min_blur_ratio?: number | null;
  min_box_sharpness?: number | null;
  max_box_exposure?: number | null;
  face_eyes?: 'open' | 'closed' | null;
  face_smiling?: boolean | null;
  min_face_sharpness?: number | null;
  needs_new_class?: boolean | null;
  on_negative_frame?: boolean | null;
  open_vocab_set?: string | null;
  origin?: ItemOrigin[];
  proposed_by_import?: boolean | null;
  region_gate_skipped?: boolean | null;
  /** The item has a box whose folded text matches this (at most 200 characters). */
  region_text?: string | null;
  region_text_match?: TextMatch;
  review_dismissed?: boolean | null;
  review_status?: ReviewStatus[];
  review_tab?: string | null;
  source?: string | null;
  source_prompt?: string | null;
  taken_from?: string | null;
  taken_to?: string | null;
  /** Items whose box came from one of these detectors (served ids, `name@version`; OR). */
  detectors?: string[];
  /** true: what an export writes; false: objects with a class left out by exclusion or by a
   *  switched-off detector. */
  in_training_set?: boolean | null;
  /** Excluded objects given one of these reasons (OR). */
  excluded_reason?: string[];
}

/** `ClassCount` in `SelectionSummary.by_class`. */
export interface SelectionClassCount {
  class_name: string;
  count: number;
}

/** `POST {P}/selection/summary` (`SelectionSummary`): what a bulk action would
 *  touch. `summary_text` is rendered verbatim. */
export interface SelectionSummary {
  detections: number;
  images: number;
  clusters: number;
  locked: number;
  in_holdout: number;
  by_class: SelectionClassCount[];
  taken_from?: string | null;
  taken_to?: string | null;
  located: number;
  summary_text: string;
}

/** `GET {P}/exclude_reasons` entry (`ExcludeReasonEntry`). */
export interface ExcludeReasonEntry {
  id: string;
  label: string;
  confirm: string | null;
}

/** `ItemSelection` (request body schema). */
export interface ItemSelection {
  crop_ids?: string[] | null;
  filter?: ItemFilter | null;
  include_excluded?: boolean;
  include_test?: boolean;
  limit?: number | null;
  sample?: SelectionSample | null;
  seed?: number;
}

/** What a `dry_run: true` selection write returns: the count the write
 *  would change, and nothing written (`SelectionDryRunResponse`). */
export interface SelectionDryRun {
  dry_run: true;
  selected: number;
}

/** `BatchExcludeResponse` / `BatchUnexcludeResponse`: `updated_ids` is the
 *  undo target. */
export interface SelectionExcludeResult {
  excluded?: number;
  unexcluded?: number;
  updated_ids: string[];
  errors: number;
  /** The operation; undo it with `POST /label_ops/{op_id}/undo`. Null when nothing was written. */
  op_id: string | null;
}

/** `VectorRefresh` on every region write: boxes embedded now, and boxes
 *  still without a valid vector (retry with a reprocess `embed`). */
export interface VectorRefresh {
  embedded: number;
  pending: number;
}
