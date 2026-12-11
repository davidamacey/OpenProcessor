// Owner: Track B (v0.4.0 generic detector, ingest policy, embedding).
// Wire types for the `IngestPolicy*`, `IngestDetector*`, `SeedFromDetector*`
// and `DetectionsSummary` schemas of the vendored contract
// (`contracts/openapi/curation.json`), pinned key for key by
// `contract/detectorContract.test.ts`.
import type { ActivateResponse, ActiveRef, ValidationReport } from '$lib/types_config';
import type { ReprocessRequest } from '$lib/types_import';

/** `IngestDetectorLabel`: one class the deployment's detector can emit. */
export interface IngestDetectorLabel {
  class_id: number;
  name: string;
  slug: string;
}

/** `IngestDetectorInfo`: the `detector` block of `GET /ingest/config`. */
export interface IngestDetectorInfo {
  model: string;
  /** The name to show; `model` is the id. */
  display_name: string;
  version: string;
  input_size: number;
  assigns_class: boolean;
  confidence_floor_applies: boolean;
  n_labels: number;
  labels: IngestDetectorLabel[];
}

export const CLASS_RESOLUTIONS = ['proposal', 'by_name'] as const;
export type ClassResolution = (typeof CLASS_RESOLUTIONS)[number];

export const EMBEDDING_MODES = ['all', 'selected', 'lazy', 'none'] as const;
export type EmbeddingMode = (typeof EMBEDDING_MODES)[number];

/** `DetectFilter`: which detections an ingest keeps. */
export interface DetectFilter {
  class_resolution?: ClassResolution;
  classes?: string[] | null;
  exclude_classes?: string[];
  max_per_image?: number | null;
  min_box_area_frac?: number | null;
  min_confidence?: number | null;
}

/** `EmbeddingPolicy`: which kept detections get a vector at ingest. */
export interface EmbeddingPolicy {
  classes?: string[];
  max_per_image?: number | null;
  min_box_area_frac?: number | null;
  min_confidence?: number | null;
  mode?: EmbeddingMode;
}

/** `ClusteringPolicy`: false = no automatic placement, refresh or idle retrain. */
export interface ClusteringPolicy {
  automatic?: boolean;
}

/** `IngestPolicy`: the served policy (a GET). */
export interface IngestPolicy {
  detect?: DetectFilter;
  clustering?: ClusteringPolicy;
  embedding?: EmbeddingPolicy;
  revision?: number;
}

/** `IngestPolicyBody`: the preview request. */
export interface IngestPolicyBody {
  detect?: DetectFilter;
  clustering?: ClusteringPolicy;
  embedding?: EmbeddingPolicy;
}

/** `IngestPolicyUpdate`: the PUT request. */
export interface IngestPolicyUpdate extends IngestPolicyBody {
  expected_revision: number;
}

/** `IngestPolicyPutResponse`. */
export interface IngestPolicyPutResponse extends IngestPolicyBody {
  revision?: number;
  unknown_names?: string[];
}

/** `PolicyPreviewClass`. */
export interface PolicyPreviewClass {
  name: string;
  /** The name to show; `name` is the id. */
  display_name: string;
  would_embed: number;
  would_not_embed: number;
}

/** `IngestPolicyPreview`. */
export interface IngestPolicyPreview {
  total_items: number;
  scanned: number;
  truncated: boolean;
  would_embed: number;
  would_not_embed: number;
  /** Of `would_embed`, items that embed only because a human or validated
   *  label always embeds (counted for items stored with a vector). */
  embedded_because_labeled: number;
  estimated_vector_mb: number;
  by_class: PolicyPreviewClass[];
}

/** `SeedFromDetectorRequest`. */
export interface SeedFromDetectorRequest {
  dry_run?: boolean;
  group?: string;
  names?: string[] | null;
}

export interface SeededClass {
  class_id: number | null;
  detector_label: string;
  name: string;
}

export const SEED_SKIP_REASONS = ['exists', 'deprecated'] as const;
export type SeedSkipReason = (typeof SEED_SKIP_REASONS)[number];

export interface SeedSkipped {
  detector_label: string;
  name: string;
  reason: SeedSkipReason;
}

export const SEED_CONFLICT_REASONS = ['duplicate_slug', 'unnamed_label'] as const;
export type SeedConflictReason = (typeof SEED_CONFLICT_REASONS)[number];

export interface SeedConflict {
  class_id_in_detector: number;
  detector_label: string;
  reason: SeedConflictReason;
}

export interface SeedFromDetectorResponse {
  conflicts: SeedConflict[];
  created: SeededClass[];
  detector_model: string;
  dry_run: boolean;
  skipped: SeedSkipped[];
}

/** `EmbeddingByState`: always complete in a served response. */
export interface EmbeddingByState {
  deferred?: number;
  embedded?: number;
  failed?: number;
  not_selected?: number;
}

export interface EmbeddingBreakdown {
  by_state: EmbeddingByState;
  embedded: number;
  not_embedded: number;
}

export interface LabelSummary {
  count: number;
  embedding: EmbeddingBreakdown;
  name: string;
}

export interface DetectionsSummary {
  by_label: LabelSummary[];
  embedding: EmbeddingBreakdown;
  labels_truncated: boolean;
  suggested_reprocess: ReprocessRequest | null;
  total: number;
}

/** `IngestProfileSummary`: one row of `GET /ingest_profiles`. */
export interface IngestProfileSummary {
  name: string;
  source: 'stored' | 'template';
  read_only: boolean;
  revision: number | null;
  etag: string;
  /** The model of every detector of the profile, main detector first. */
  models: string[];
  /** The label before the model list ("Detector" or "Detectors"), as served. */
  models_heading: string;
  active: boolean;
  active_revision?: number | null;
  updated_at?: string | null;
  /** False when the stored body cannot be read any more (a retired field); then it is refused for use. */
  valid?: boolean;
  /** The plain reason a profile is not valid, as served. */
  invalid_reason?: string | null;
}

/** The served cost of a profile body: `IngestProfileDoc` and `POST /ingest_profiles/validate`. */
export interface IngestProfileCost {
  model_calls_per_photo: number;
  cost_sentence: string;
  /** Null unless the first detector differs from the active profile's. */
  main_change_sentence: string | null;
}

/** `IngestDetectorSpec`: one entry of a profile's detector list. A null knob inherits the deployment value. */
export interface IngestDetectorSpec {
  model: string;
  version: string;
  input_size: number | null;
  labels_path: string;
  confidence_floor: number | null;
  batch_limit: number | null;
}

/** `IngestProfileBody`: the detectors an ingest runs, main detector first. */
export interface IngestProfileBody extends Record<string, unknown> {
  detectors: IngestDetectorSpec[];
}

/** `IngestProfileFieldSchema`: one served row per detector field and scope. */
export interface IngestProfileFieldSchema {
  scope: 'main' | 'later';
  field: string;
  label: string;
  type: 'string' | 'int' | 'float';
  default: string | number | null;
  min: number | null;
  max: number | null;
  help: string;
  choices: string[];
}

/** `IngestProfileSchema`: `GET /ingest_profiles/schema` (the rows and the cap the editor reads). */
export interface IngestProfileSchema {
  fields: IngestProfileFieldSchema[];
  max_detectors: number;
}

/** `IngestProfileDoc`: `GET /ingest_profiles/{name}`, a revision, and the save answer. */
export interface IngestProfileDoc extends IngestProfileCost {
  name: string;
  source: 'stored' | 'template';
  read_only: boolean;
  revision: number | null;
  etag: string;
  description: string;
  body: IngestProfileBody;
  created_at: string | null;
  updated_at: string | null;
  cloned_from: string | null;
  active: boolean;
  active_revision: number | null;
  validation: ValidationReport | null;
}

/** `IngestProfileValidation`: `POST /ingest_profiles/validate` (the report and the served cost). */
export interface IngestProfileValidation extends ValidationReport, IngestProfileCost {}

/** `IngestProfileCreateRequest`: `POST /ingest_profiles`. A field an entry leaves out takes the
 *  backend's own default. */
export interface IngestProfileCreateRequest {
  name: string;
  description: string;
  body: {
    detectors: Array<Pick<IngestDetectorSpec, 'model'> & Partial<IngestDetectorSpec>>;
  };
}

/** `IngestProfileActivateResponse`: the activation answer plus the served main-detector warning. */
export interface IngestProfileActivateResponse extends ActivateResponse {
  main_change_sentence: string | null;
}

/** `IngestProfileList`: `GET /ingest_profiles` (the fields the picker reads). */
export interface IngestProfileList {
  profiles: IngestProfileSummary[];
  active: ActiveRef;
  config_revision: number;
  stale?: boolean;
}
