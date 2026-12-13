/**
 * The compare view's route (`{prefix}/library/compare`): each photo's picture pyramid, where to
 * look and its measured facts. Wire models are the generated `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, scoped } from '$lib/api';
import type { CompareResponse } from '$contracts/ts/libraryWire';

/** `GET {L}/compare?image_ids=a&image_ids=b`: two to four photos, in the order asked. */
export function getCompare(
  imageIds: readonly string[],
  signal?: AbortSignal,
): Promise<CompareResponse> {
  const query = imageIds.map((id) => `image_ids=${encodeURIComponent(id)}`).join('&');
  return apiFetch<CompareResponse>(`${scoped()}/library/compare?${query}`, {}, signal);
}
