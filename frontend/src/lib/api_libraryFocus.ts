/**
 * The focus overlay's route (`{prefix}/library/photos/{id}/focus`): a photo's sharpness grid with the
 * regions and cause the server read from it. Wire models are the generated `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, scoped } from '$lib/api';
import type { FocusMap } from '$contracts/ts/libraryWire';

/** `GET {L}/photos/{id}/focus`; 404 `grid_absent` while the photo has no stored grid. */
export function getPhotoFocus(imageId: string, signal?: AbortSignal): Promise<FocusMap> {
  return apiFetch<FocusMap>(
    `${scoped()}/library/photos/${encodeURIComponent(imageId)}/focus`,
    {},
    signal,
  );
}
