/**
 * `GET,PATCH {prefix}/settings/features`: a project's curation features. Pinned to the OpenAPI by
 * `contract/projectFeaturesContract.test.ts`. The words and the options are served; this file
 * holds only the shapes (the `scores` literal is the one list the contract test checks).
 */

export const SCORES_MODES = ['off', 'shadow', 'on'] as const;
export type ScoresMode = (typeof SCORES_MODES)[number];

export interface LabelledChoice {
  value: string;
  label: string;
}

export interface SettingWords {
  /** The setting's name, e.g. `semantic_search`. */
  field: string;
  label: string;
  help: string;
}

export interface FloatBounds {
  minimum: number;
  maximum: number;
  default: number;
}

export interface ProjectFeaturesOptions {
  scores: LabelledChoice[];
  probe_actionable_min_confidence: FloatBounds;
  max_terms: number;
  max_term_length: number;
}

export interface ProjectFeatureValues {
  scores: ScoresMode;
  semantic_search: boolean;
  viz_projection: boolean;
  select_diverse: boolean;
  generic_terms: string[];
  non_object_terms: string[];
  probe_actionable_min_confidence: number;
}

export interface ProjectFeaturesAnswer extends ProjectFeatureValues {
  /** `0` while nothing is stored; sent back as `expected_revision`. */
  revision: number;
  stored: boolean;
  settings: SettingWords[];
  options: ProjectFeaturesOptions;
}

export interface ProjectFeaturesPatch extends Partial<ProjectFeatureValues> {
  expected_revision: number;
}
