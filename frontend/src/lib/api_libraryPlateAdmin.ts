/**
 * What a library does about all of its plate text at once (`{prefix}/library/identity_text`): the
 * estimate shown before plate reading is turned on, and the removal of every stored reading.
 * Wire models are the generated `contracts/ts/libraryWire.ts`. The mode itself is the policy of
 * `$lib/api_identityText`.
 */
import { apiFetch, scoped } from '$lib/api';
import type { IdentityTextEstimate, IdentityTextPurge } from '$contracts/ts/libraryWire';

/** `GET {L}/identity_text/estimate`: the photos plate reading would look at, and the sentence that
 *  says so. Served while reading is off too: it is read to decide whether to turn it on. */
export function getPlateEstimate(signal?: AbortSignal): Promise<IdentityTextEstimate> {
  return apiFetch<IdentityTextEstimate>(
    `${scoped()}/library/identity_text/estimate`,
    {},
    signal,
  );
}

/** `POST {L}/identity_text/purge` -> 202: removes every stored reading of the library. 409
 *  `identity_text_still_on` while reading is on, 409 `job_busy` while another text job runs. A
 *  repeat with the same `Idempotency-Key` answers the same job, so the key belongs to one click. */
export function purgePlateText(idempotencyKey: string): Promise<IdentityTextPurge> {
  return apiFetch<IdentityTextPurge>(`${scoped()}/library/identity_text/purge`, {
    method: 'POST',
    headers: { 'Idempotency-Key': idempotencyKey },
  });
}
