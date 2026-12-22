/**
 * The detector the Models screen sends a person to the ingest profiles with: a query value that
 * travels from the policy page to the profile editor, which has it chosen in "Detector to add".
 */
import { projectHref } from '$lib/projectPaths';

export const DETECTOR_PARAM = 'detector';

const query = (detector: string | null | undefined): '' | `?${string}` =>
  detector ? `?${DETECTOR_PARAM}=${encodeURIComponent(detector)}` : '';

/** The ingest policy (and its profile list) of a library or project, for adding `detector`. */
export function ingestPolicyHref(detector: string, slug: string): string {
  return projectHref(`/settings/ingest-policy${query(detector)}`, slug);
}

/** One ingest profile's editor under the active project. */
export function ingestProfileHref(name: string, detector?: string | null): string {
  return projectHref(
    `/settings/ingest-profiles/${encodeURIComponent(name)}${query(detector)}`,
  );
}
