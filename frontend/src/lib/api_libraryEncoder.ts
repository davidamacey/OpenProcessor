/**
 * The library's search model (`{prefix}/library/encoder`): which model the library's photos were
 * embedded with, which one the library chose, which ones this install has built, the state of the
 * re-embed between them, and the writes that change the choice and start the re-embed. Wire models
 * are the generated `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, scoped } from '$lib/api';
import type { LibraryEncoder, LibraryEncoderChoice } from '$contracts/ts/libraryWire';

/** `GET {L}/encoder`: the state, the served sentence for it and, while re-embedding, the progress. */
export function getLibraryEncoder(signal?: AbortSignal): Promise<LibraryEncoder> {
  return apiFetch<LibraryEncoder>(`${scoped()}/library/encoder`, {}, signal);
}

/** `POST {L}/encoder/re_embed`: 202 with the status when builds were queued, 200 with the status
 *  when there is nothing to queue. A repeat with the same `Idempotency-Key` answers the same
 *  jobs, so the key belongs to one click and is sent again on that click's retries only. */
export function reEmbedLibrary(idempotencyKey: string): Promise<LibraryEncoder> {
  return apiFetch<LibraryEncoder>(`${scoped()}/library/encoder/re_embed`, {
    method: 'POST',
    headers: { 'Idempotency-Key': idempotencyKey },
  });
}

/** `PUT {L}/encoder` (the library's owner): choose the encoder and start the re-embed to it. 202
 *  when builds were queued, 200 when there was nothing to queue; 409 `encoder_not_built`,
 *  `revision_conflict` or `encoder_fixed` with a served sentence. */
export function chooseLibraryEncoder(
  choice: LibraryEncoderChoice,
  idempotencyKey: string,
): Promise<LibraryEncoder> {
  return apiFetch<LibraryEncoder>(`${scoped()}/library/encoder`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json', 'Idempotency-Key': idempotencyKey },
    body: JSON.stringify(choice),
  });
}
