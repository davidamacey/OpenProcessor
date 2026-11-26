/**
 * The library's search model (`{prefix}/library/encoder`): which model the library's photos were
 * embedded with, which one this install serves, the state of the re-embed between them, and the
 * write that starts it. Wire models are the generated `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, scoped } from '$lib/api';
import type { LibraryEncoder } from '$contracts/ts/libraryWire';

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
