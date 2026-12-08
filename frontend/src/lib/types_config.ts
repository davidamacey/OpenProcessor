/**
 * Wire types shared by every editable config resource OpenProcessor serves
 * from its config store: prompt packs and region profiles.
 * `any_domain_plan.md` §7.1 (the shared models), §7.2 and §7.3 (the common
 * envelopes: revisions, clone, update, activate).
 *
 * Built against the frozen spec before the backend lands prompt packs and region profiles, so nothing
 * here is pinned to the vendored OpenAPI yet.
 */

import type { ModelSharingUser } from '$lib/types_models';

export type ValidationSeverity = 'error' | 'warning' | 'info';

/** §7.1 `ValidationIssue`. `field` is a dotted path; null = whole body. */
export interface ValidationIssue {
  code: string;
  /** Unique within the response (`code[:field]`, `#2` on a repeat). */
  id: string;
  severity: ValidationSeverity;
  field: string | null;
  message: string;
  detail: Record<string, unknown>;
  bypassable: boolean;
}

/** §7.1 `ValidationReport`. `force_allowed` is the only thing that offers
 *  "Activate anyway". */
export interface ValidationReport {
  ok: boolean;
  errors: ValidationIssue[];
  warnings: ValidationIssue[];
  force_allowed: boolean;
}

/** §7.1 `ActiveRef`. `name: null` = nothing active on the axis (source
 *  `off`: an explicit deactivation; source `env` with no name: no
 *  activation and no env default, i.e. for a region profile none is
 *  configured and the region stage does not run; a pack is never nameless
 *  with source `env`).
 *  `revision: null` for a source without revisions (builtin, file, env,
 *  registered). */
export interface ActiveRef {
  name: string | null;
  revision: number | null;
  /** The name to show; `name` is the id. Null when `name` is null. */
  display_name?: string | null;
}

/** Where a config doc comes from. No served labels. */
export type ConfigSource =
  'builtin' | 'file' | 'stored' | 'template' | 'env' | 'registered' | (string & {});

/** `ActiveConfigResponse.source`: where the active value came from. `off`
 *  is an explicit deactivation, distinct from `env` (never activated; the
 *  env/file default applies and `active.name` names it, nameless only when
 *  no env default is configured). */
export type ActiveSource = 'stored' | 'env' | 'off';

/** `ActiveConfigResponse.axis`. */
export type ConfigAxis =
  'prompt_pack' | 'detection_profile' | 'vlm' | 'open_vocab' | 'ingest_profile';

/** One `applied[]` entry (§7.3 `AppliedRuntime`). */
export interface AppliedRuntime {
  process: string;
  host: string;
  applied_config_revision: number;
  profile: ActiveRef;
  pack: ActiveRef;
  /** `null`: the worker never reported a VLM axis. `{name: null,
   *  revision: null}`: it reported "no VLM". */
  vlm: ActiveRef | null;
  applied_at: string | null;
  lagging: boolean;
}

/** `GET /{resource}/active`, and the activate / rollback / deactivate
 *  response. `source`, `activated_at` and `applied` are served by the
 *  backend (`applied` is `[]` when no runtime has
 *  reported); the panels render them as served, never inferred. */
export interface ActiveConfigResponse {
  axis: ConfigAxis;
  active: ActiveRef;
  source: ActiveSource;
  activated_at: string | null;
  previous: ActiveRef | null;
  config_revision: number;
  stale: boolean;
  applied: AppliedRuntime[];
}

/** `POST /prompt_packs/{name}/activate` → 200 (`ActivateResponse`): the new
 *  active state plus the activation gate's validation report. */
export interface ActivateResponse extends ActiveConfigResponse {
  validation: ValidationReport;
}

/** What the shared editor reads of any config document. A resource that
 *  serves no `source`, `read_only` or `validation` (the research presets)
 *  leaves them out: every document is then a stored, editable one. */
export interface ConfigDocCore<B> {
  name: string;
  revision: number | null;
  description: string | null;
  body: B;
  source?: ConfigSource;
  read_only?: boolean;
  validation?: ValidationReport | null;
}

/** The fields every config doc (`GET /{resource}/{name}`) carries. */
export interface ConfigDocBase<B> {
  name: string;
  source: ConfigSource;
  read_only: boolean;
  revision: number | null;
  etag: string;
  description: string | null;
  body: B;
  created_at: string | null;
  updated_at: string | null;
  updated_by: string | null;
  cloned_from: string | null;
  /** Absent on a doc whose resource serves no per-doc `active` (a VLM
   *  endpoint serves `active_in` instead): shared components show the
   *  active chip only when this is `true`. */
  active?: boolean;
  active_revision?: number | null;
  validation: ValidationReport | null;
}

export interface ConfigRevision {
  revision: number;
  saved_at: string | null;
  cloned_from: string | null;
  description: string | null;
}

export interface ConfigRevisionList {
  name: string;
  revisions: ConfigRevision[];
}

export interface ConfigCloneRequest {
  new_name: string;
  revision: number | null;
  /** `"template"` disambiguates a template from a doc of the same name. */
  source: ConfigSource | null;
  description: string | null;
  /** Copy the doc of this name from another project; omitted otherwise. */
  from_project?: string | null;
}

export interface ConfigUpdateRequest<B> {
  expected_revision: number;
  description: string | null;
  body: B;
}

export interface ConfigActivateRequest {
  revision: number | null;
  expected_active: ActiveRef;
  force: boolean;
}

export interface ConfigValidateRequest<B> {
  name: string | null;
  body: B;
}

/** `ConfigErrorDetail` (§7.1): every 4xx from a config route is
 *  `{detail: ConfigErrorDetail}`. Only the fields these editors read. */
export interface ConfigErrorDetail {
  error: string;
  message: string;
  current_revision?: number | null;
  report?: ValidationReport | null;
  current?: ActiveRef | null;
  /** 422 `validation_failed` of a save: one served line per refused field. */
  reasons?: string[] | null;
  axis?: string | null;
  valid_ids?: string[] | null;
  // VLM / combine / test-on-crop refusals (contract f582aa05): each present only on the
  // codes that carry it.
  endpoint?: string | null;
  activate_via?: string | null;
  requested?: string | null;
  projects?: string[] | null;
  /** 409 `in_use` on a model sharing write: each project with its profile. */
  used_by?: ModelSharingUser[] | null;
  crop_ids?: string[] | null;
  limit?: number | null;
  jobs?: ConfigErrorJobRef[] | null;
  /** 409 `project_owned_model` on the global model delete: the project
   *  that promoted the model, whose own route deletes it. */
  owner_project?: string | null;
}

/** One running job blocking a lifecycle action (contract `JobRefWire`). */
export interface ConfigErrorJobRef {
  kind: string;
  kind_label: string;
  id: string;
  label: string;
  started_at?: string | null;
}
