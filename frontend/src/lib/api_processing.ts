/**
 * Processing wrappers (`{prefix}/processing*`): which stages a library or workspace runs on new
 * photos. The view the backend serves carries every decision (rows, presets, effects, linked
 * switches); these only read and write it. Import from `$lib/api_processing` directly; never
 * re-exported from `api.ts` (that would make the two modules circular).
 */
import type {
  ProcessingProposal,
  ProcessingUpdate,
  ProcessingView,
} from '$contracts/ts/curationWire';
import { apiFetch, scoped } from '$lib/api';

/** `GET /processing`. 409 `processing_invalid` when the stored choice breaks the rules. */
export function getProcessing(signal?: AbortSignal): Promise<ProcessingView> {
  return apiFetch<ProcessingView>(`${scoped()}/processing`, {}, signal);
}

/** `PUT /processing` (409 `revision_conflict`; 422 `processing_invalid` with the reason). */
export function putProcessing(
  body: ProcessingUpdate,
  signal?: AbortSignal,
): Promise<ProcessingView> {
  return apiFetch<ProcessingView>(
    `${scoped()}/processing`,
    { method: 'PUT', body: JSON.stringify(body) },
    signal,
  );
}

/** `POST /processing/preview`: the view of a proposed choice, nothing written. */
export function previewProcessing(
  body: ProcessingProposal,
  signal?: AbortSignal,
): Promise<ProcessingView> {
  return apiFetch<ProcessingView>(
    `${scoped()}/processing/preview`,
    { method: 'POST', body: JSON.stringify(body) },
    signal,
  );
}
