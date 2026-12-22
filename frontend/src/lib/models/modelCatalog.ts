/**
 * `GET /models/catalog` (administrator): every model of the deployment, what it is for, what it
 * holds and whether it is on. The answer carries the words and lists the Models screen shows.
 * A model is turned on or off through the server settings' `models` section.
 * Pinned key-for-key to `contracts/openapi/core.json` by `contract/modelCatalogContract.test.ts`.
 */
import { apiFetch, coreApi } from '$lib/api';
import type { ExportStatus } from '$lib/types_models';

export type CatalogKind = 'built_in' | 'add_on' | 'uploaded' | 'promoted';
export type CatalogGroupKey = 'library' | 'on_demand' | 'add_ons' | 'yours';
export type CatalogEngineState = 'READY' | 'LOADING' | 'UNLOADING' | 'UNAVAILABLE';
export type CatalogVramSource = 'engine_record' | 'measured' | 'unknown';
export type CatalogUserKind = 'ingest_profile' | 'region_profile' | 'video_default';

export interface CatalogStage {
  stage: string;
  label: string;
}

export interface CatalogUser {
  kind: CatalogUserKind;
  project: string | null;
  profile: string | null;
  words: string;
}

/** The newest export of an uploaded model. */
export interface CatalogConversion {
  state: ExportStatus;
  step: string;
  progress: number;
  code: string | null;
  words: string;
}

export interface CatalogModel {
  name: string;
  display_name: string;
  kind: CatalogKind;
  group: CatalogGroupKey;
  purpose: string;
  task: string | null;
  stages: CatalogStage[];
  model_set: string;
  project: string | null;
  in_start_list: boolean;
  on: boolean;
  can_turn_off: boolean;
  locked_reason: string | null;
  built: boolean;
  state: CatalogEngineState | null;
  state_reason: string | null;
  state_words: string;
  disk_mib: number | null;
  vram_mib: number | null;
  vram_source: CatalogVramSource;
  vram_words: string;
  last_used_at: string | null;
  class_names: string[];
  conversion: CatalogConversion | null;
  used_by: CatalogUser[];
  used_by_more: number;
}

export interface CatalogGroup {
  key: CatalogGroupKey;
  title: string;
  help: string;
}

export interface CatalogService {
  name: string;
  tier: string;
  words: string;
}

export interface CatalogCard {
  name: string | null;
  total_mib: number | null;
  engine_mib: number | null;
  reserve_mib: number;
  free_for_models_mib: number | null;
  words: string;
  services: CatalogService[];
}

export interface ModelCatalog {
  models: CatalogModel[];
  /** In the order the screen shows them. */
  groups: CatalogGroup[];
  card: CatalogCard;
  more_not_listed: boolean;
  engine_reachable: boolean;
  /** The `expected_revision` of the settings change that turns a model on or off. */
  settings_revision: number;
  upload_words: string;
  applies_words: string;
}

export function getModelCatalog(signal?: AbortSignal): Promise<ModelCatalog> {
  return apiFetch<ModelCatalog>(`${coreApi()}/models/catalog`, {}, signal);
}
