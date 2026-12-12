/**
 * What a library does about all of its plate text at once (`{prefix}/library/plate_text`): the
 * estimate shown before plate reading is turned on, and the removal of every stored reading.
 * Wire models are the generated `contracts/ts/libraryWire.ts`. The mode itself is the policy of
 * `$lib/api_plateText`.
 */
import { apiFetch, scoped } from '$lib/api';
import type { PlateTextEstimate, PlateTextPurge } from '$contracts/ts/libraryWire';

/** `GET {L}/plate_text/estimate`: the photos plate reading would look at, and the sentence that
 *  says so. Served while reading is off too: it is read to decide whether to turn it on. */
export function getPlateEstimate(signal?: AbortSignal): Promise<PlateTextEstimate> {
  return apiFetch<PlateTextEstimate>(
    `${scoped()}/library/plate_text/estimate`,
    {},
    signal,
  );
}

/** `POST {L}/plate_text/purge` -> 202: removes every stored reading of the library. 409
 *  `plate_text_still_on` while reading is on, 409 `job_busy` while another text job runs. A
 *  repeat with the same `Idempotency-Key` answers the same job, so the key belongs to one click. */
export function purgePlateText(idempotencyKey: string): Promise<PlateTextPurge> {
  return apiFetch<PlateTextPurge>(`${scoped()}/library/plate_text/purge`, {
    method: 'POST',
    headers: { 'Idempotency-Key': idempotencyKey },
  });
}
