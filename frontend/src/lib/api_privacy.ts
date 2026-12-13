/**
 * The privacy settings of a project (`{P}/privacy`): the plate mode and its retention, and what
 * faces and plates look like on each surface. Wire models are the generated
 * `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, scoped } from '$lib/api';
import type { PrivacySettings, PrivacyUpdate } from '$contracts/ts/libraryWire';

/** `GET {P}/privacy`: the settings, the deployment ceiling and the modes offered. */
export function getPrivacy(signal?: AbortSignal): Promise<PrivacySettings> {
  return apiFetch<PrivacySettings>(`${scoped()}/privacy`, {}, signal);
}

/** `PUT {P}/privacy`: the whole row. 409 `revision_conflict` when `expected_revision` is stale,
 *  409 `plate_text_unavailable` while the plate detector is not installed, 422
 *  `plate_text_mode_above_ceiling` for a mode the deployment does not allow. */
export function putPrivacy(body: PrivacyUpdate): Promise<PrivacySettings> {
  return apiFetch<PrivacySettings>(`${scoped()}/privacy`, {
    method: 'PUT',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(body),
  });
}
