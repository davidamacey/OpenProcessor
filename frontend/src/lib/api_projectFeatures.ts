/**
 * Project features (`{prefix}/settings/features`): which optional curation features the project
 * has on, and its labelling words. The server serves the defaults, the words and the options;
 * these only read and write. Import from `$lib/api_projectFeatures` directly.
 */
import { apiFetch, scoped } from '$lib/api';
import type {
  ProjectFeaturesAnswer,
  ProjectFeaturesPatch,
} from '$lib/types_project_features';

/** `GET /settings/features`. 500 `project_features_unreadable` names the fields that do not validate. */
export function getProjectFeatures(signal?: AbortSignal): Promise<ProjectFeaturesAnswer> {
  return apiFetch<ProjectFeaturesAnswer>(`${scoped()}/settings/features`, {}, signal);
}

/** `PATCH /settings/features`: only the fields sent change. 409 `revision_conflict`; 422 names the field. */
export function patchProjectFeatures(
  body: ProjectFeaturesPatch,
  signal?: AbortSignal,
): Promise<ProjectFeaturesAnswer> {
  return apiFetch<ProjectFeaturesAnswer>(
    `${scoped()}/settings/features`,
    { method: 'PATCH', body: JSON.stringify(body) },
    signal,
  );
}
