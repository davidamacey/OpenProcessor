/**
 * Plate text (`{P}/plate_text/...`, workspace-project routes): the privacy mode of the
 * project and the groups of items whose boxes carry one text. The photos of a text, and the
 * search by reading, are the crops list's `region_text`, `region_text_match` and `same_text_as`.
 * Wire models are the generated `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, qs, scoped } from '$lib/api';
import { getCrops } from '$lib/api_cropRead';
import type {
  PlateTextGroups,
  PlateTextPolicy,
  PlateTextPolicyUpdate,
  PlateTextWords,
} from '$contracts/ts/libraryWire';
import type { Crop, CropFilter } from '$lib/types';
import type { CursorPage } from '$lib/types_cursor';
import type { TextMatch } from '$lib/types_itemFilter';

/** `GET {P}/plate_text/policy`: the project's mode, the deployment ceiling and the modes offered. */
export function getPlateTextPolicy(signal?: AbortSignal): Promise<PlateTextPolicy> {
  return apiFetch<PlateTextPolicy>(`${scoped()}/plate_text/policy`, {}, signal);
}

/** `PUT {P}/plate_text/policy`: 409 `revision_conflict` when `expected_revision` is stale, 422
 *  `plate_text_mode_above_ceiling` for a mode the deployment does not allow. */
export function putPlateTextPolicy(
  body: PlateTextPolicyUpdate,
): Promise<PlateTextPolicy> {
  return apiFetch<PlateTextPolicy>(`${scoped()}/plate_text/policy`, {
    method: 'PUT',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(body),
  });
}

/** `GET {P}/plate_text/words`: the label and help line of every mode, match kind and tier, and
 *  the two sentences of an empty screen. */
export function getPlateTextWords(signal?: AbortSignal): Promise<PlateTextWords> {
  return apiFetch<PlateTextWords>(`${scoped()}/plate_text/words`, {}, signal);
}

/** `GET {P}/plate_text/groups`: a page of groups, in folded-text order. */
export function listPlateTextGroups(
  cursor: string | null,
  limit: number,
  signal?: AbortSignal,
): Promise<PlateTextGroups> {
  return apiFetch<PlateTextGroups>(
    `${scoped()}/plate_text/groups${qs({ cursor, limit })}`,
    {},
    signal,
  );
}

/** What picks the photos: a reading and how it matches, or the box that stands for a group. */
export interface TextPhotoQuery {
  text?: string;
  match?: TextMatch;
  sameTextAs?: string;
}

/** The crops-list keys of plate text; `CropFilter` does not carry them. */
type TextCropFilter = CropFilter & { region_text?: string; same_text_as?: string };

/** `GET {P}/crops` narrowed by a reading (`region_text`, `region_text_match`) or by one group
 *  (`same_text_as`, `<crop_id>:<box_id>`). */
export function listPhotosOfText(
  query: TextPhotoQuery,
  cursor: string | null,
  limit: number,
  signal?: AbortSignal,
): Promise<CursorPage<Crop>> {
  const filter: TextCropFilter = {
    region_text: query.text,
    region_text_match: query.text ? query.match : undefined,
    same_text_as: query.sameTextAs,
    limit,
    cursor: cursor ?? undefined,
  };
  return getCrops(filter, cursor, signal);
}
