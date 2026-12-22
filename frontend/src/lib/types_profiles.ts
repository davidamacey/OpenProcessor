/**
 * Wire types for region-profile CRUD and the config
 * vocabulary. Every route is project-scoped
 * (`{prefix}/region_profiles...`, `{prefix}/config/vocabulary`).
 *
 * Built against the frozen spec before the backend lands region profiles, so nothing
 * here is pinned to the vendored OpenAPI yet. Where the spec leaves a
 * shape open, the type is the literal reading of it.
 */

import type {
  ActivateResponse,
  ActiveRef,
  ConfigDocBase,
  ConfigSource,
  ConfigUpdateRequest,
  ConfigValidateRequest,
} from './types_config';
import type { ReprocessRequest } from './types_import';
import type { SegmenterAvailability } from './types_openVocab';

/** A value of one profile field, JSON-typed (§7.3: tuples -> arrays,
 *  frozensets -> sorted arrays). */
export type ProfileFieldValue =
  string | number | boolean | null | string[] | number[] | Record<string, unknown>;

/**
 * A profile body: every `DetectionProfile` field except `name`, keyed by
 * the schema's `field` ids. Kept as a record so a field the backend adds
 * renders from the schema alone.
 */
export type RegionProfileBody = Record<string, ProfileFieldValue>;

/** One `GET /region_profiles` `profiles[]` row (§7.3). */
export interface RegionProfileSummary {
  name: string;
  /** The name to show for the profile; `display_name` below is the label of its regions. */
  profile_display_name: string;
  source: ConfigSource;
  read_only: boolean;
  revision: number | null;
  etag: string;
  display_name: string | null;
  display_name_singular?: string | null;
  region_class_name: string | null;
  text_reader: string | null;
  reads_text: boolean;
  detector_model: string | null;
  /** The name to show for the detector; empty without one. */
  detector_display_name: string;
  segmenter_text_prompt: string | null;
  parent_classes: string[];
  max_regions_per_item: number | null;
  active: boolean;
  /** Present when `active`: the revision that is active (§4.4 "saved r4,
   *  active r3"). */
  active_revision?: number | null;
  updated_at: string | null;
}

/** One `templates[]` row: clone-only, never activatable (§4.1). */
export interface RegionProfileTemplate {
  name: string;
  source: ConfigSource;
  read_only: boolean;
  path: string;
  display_name: string | null;
  reads_text: boolean;
}

export interface RegionProfileList {
  profiles: RegionProfileSummary[];
  /** Served only with `include_templates=true`. */
  templates?: RegionProfileTemplate[];
  active: ActiveRef;
  config_revision: number;
  stale: boolean;
}

/** `effective` on a profile doc: what the saved revision does. */
export interface RegionProfileEffective {
  reads_text: boolean;
  text_hint_active: boolean;
  legs: string[];
  segmenter_enabled: boolean;
}

/** `GET /region_profiles/{name}` and `.../revisions/{rev}`. */
export interface RegionProfileDoc extends ConfigDocBase<RegionProfileBody> {
  profile_display_name: string;
  effective?: RegionProfileEffective | null;
}

/** A schema row's value type (§7.3). */
export type ProfileFieldType =
  | 'string'
  | 'int'
  | 'float'
  | 'bool'
  | 'enum'
  | 'string_list'
  | 'int_list'
  | 'float_pair'
  | 'rgb'
  | 'string_map';

/** The §7.3 `choices_from` lists. */
export type ChoicesFrom =
  | 'detectors'
  | 'segmenters'
  | 'ocr_rec_models'
  | 'ocr_line_reader_models'
  | 'text_recognizers'
  | 'registry_classes'
  | 'text_reader_modes'
  | 'vlm_catalog'
  | 'secret_refs'
  | (string & {});

/** The uniform `{id, label}` every vocabulary list entry carries: store
 *  `id`, show `label`. */
export interface Choice {
  id: string;
  label: string;
}

/** `applies_when` (§7.3): the GUI dims a field whose leg / mode is off. */
export type AppliesWhen =
  'detector' | 'segmenter' | 'reads_text' | 'text_hint' | (string & {});

/** One `GET /region_profiles/schema` `fields[]` row (§7.3). */
export interface ProfileSchemaField {
  field: string;
  label: string;
  group: string;
  type: ProfileFieldType;
  default: ProfileFieldValue;
  min: number | null;
  max: number | null;
  enum: Choice[] | null;
  advanced: boolean;
  applies_when: AppliesWhen | null;
  choices_from?: ChoicesFrom | null;
  /** What the "none" option means for this field: its stored id (`""`)
   *  and label. `null` = no empty choice. */
  empty_choice?: { id: string | null; label: string } | null;
  help: string;
}

export interface ProfileSchemaGroup {
  id: string;
  label: string;
}

export interface RegionProfileSchema {
  fields: ProfileSchemaField[];
  groups: ProfileSchemaGroup[];
}

export type ProfileUpdateRequest = ConfigUpdateRequest<RegionProfileBody>;
export type ProfileValidateRequest = ConfigValidateRequest<RegionProfileBody>;

/** `SegmenterPromptValidateRequest`: the text-only prompt check. The
 *  response is a `ValidationReport`. */
export interface SegmenterPromptValidateRequest {
  text_prompt: string;
  /** True when the profile has no detector, so an empty prompt is an error. */
  sole_leg?: boolean;
}

/** One `by_profile[]` row of `ActivationImpact`. */
export interface ImpactByProfile {
  name: string | null;
  revision: number | null;
  count: number;
}

/** `GET /region_profiles/active/impact` (§4.6, §7.3). `suggested_reprocess`
 *  is the Reprocess request (absent when no reprocess is suggested). */
export interface ActivationImpact {
  items_total: number;
  by_profile: ImpactByProfile[];
  validated_items: number;
  unseeded_items: number;
  pending_items: number;
  pending_not_matching: number;
  stale_items: number;
  suggested_reprocess?: ReprocessRequest | null;
}

/** `POST /region_profiles/{name}/activate` → 200 (`RegionProfileActivateResponse`,
 *  §7.3): `ActivateResponse` plus the activation's `impact`. */
export interface ProfileActivateResponse extends ActivateResponse {
  impact: ActivationImpact;
}

// -- GET /config/vocabulary (§7.4) ------------------------------------------

/** A frame engine or promoted model (the `detectors[]` and `ocr.*_models` entry). */
export interface VocabModel {
  name: string;
  choice: Choice;
  source: string;
  state?: string | null;
  ready?: boolean;
  versions?: string[];
  /** The deployment's configured model for this role (OCR lists). */
  configured?: boolean;
  /** PP §5.5: the owning project, whether it is shared, and how its
   *  classes map here. */
  project?: string | null;
  shared?: boolean;
  class_mapping?: { mapped: number; unmapped: string[] } | null;
  promoted_at?: string | null;
  job_id?: string | null;
}

export interface VocabSegmenter {
  name: string;
  choice: Choice;
  endpoint: string | null;
  status: string;
  masks: boolean;
  /** the server's candidate cap and SAM 3's own score floor. */
  max_candidates: number | null;
  default_min_score: number | null;
}

export interface VocabVlmEndpoint {
  name: string;
  display_name: string;
  source: string;
  model: string | null;
  resolved_model: string | null;
  locality: string | null;
  sends_images_externally: boolean;
  status: string | null;
  max_images_per_call: number | null;
  active: boolean;
  /** The served warning of an endpoint that sends images externally. */
  warning?: string | null;
}

/** One row of the "every model choice" table. */
export interface ModelChoice {
  role: string;
  label: string;
  scope: 'per_request' | 'per_run' | 'region_profile' | 'config_store' | 'deployment';
  current: string | null;
  /** The name to show for `current`. */
  current_label?: string | null;
  dims?: number | null;
  choices: Choice[];
  settable: boolean;
  settable_via?: string | null;
  reason?: string | null;
}

export interface VocabTextReaderMode {
  id: string;
  choice: Choice;
  label: string;
  reads_text: boolean;
  needs_vlm: boolean;
  needs_ocr: boolean;
}

export interface VocabTextRecognizer {
  id: string;
  choice: Choice;
  label: string;
  needs_line_reader_model: boolean;
}

export interface VocabRegistryClass {
  class_id: number;
  class_name: string;
  /** `choice.id` is the class NAME (`parent_classes` stores names). */
  choice: Choice;
}

/** `VocabEntry`: one served id with its label and description. */
export interface VocabEntry {
  id: string;
  label: string;
  description: string;
}

/** `ReprocessVocabulary`: the words for Reprocess scopes, filter fields,
 *  job statuses and the lock rule. */
export interface ReprocessVocabulary {
  scopes: VocabEntry[];
  filter_fields: VocabEntry[];
  job_statuses: VocabEntry[];
  lock_reasons: VocabEntry[];
}

export interface ConfigVocabulary {
  detectors: VocabModel[];
  /** More detectors are allowed than `detectors` lists: the list is cut at its bound. */
  more_not_listed?: boolean;
  segmenters: VocabSegmenter[];
  /** Whether a segmenter is set up and answering, in words with the next step. */
  segmenter_status: SegmenterAvailability;
  vlm: {
    active: { name: string | null; revision?: number | null };
    endpoints: VocabVlmEndpoint[];
  };
  ocr: {
    available: boolean;
    det_models: VocabModel[];
    rec_models: VocabModel[];
    line_reader_models: VocabModel[];
  };
  /** Rendered on `/settings/models`. */
  model_choices: ModelChoice[];
  text_reader_modes: VocabTextReaderMode[];
  text_recognizers: VocabTextRecognizer[];
  registry_classes: VocabRegistryClass[];
  prompt_pack_calls?: Choice[];
  reprocess: ReprocessVocabulary;
  labels?: Record<string, Record<string, string>>;
}
