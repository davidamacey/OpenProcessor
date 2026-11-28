/**
 * The photo viewer's chapter 9 routes: the lines of text of a photo with their boxes
 * (`{prefix}/library/photos/{image_id}/text`). Wire models are the generated
 * `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, scoped } from '$lib/api';
import type { PhotoTextLines } from '$contracts/ts/libraryWire';

/** `GET {L}/photos/{image_id}/text`: the photo's lines in reading order, boxes in the displayed
 *  orientation. */
export function getPhotoTextLines(
  imageId: string,
  signal?: AbortSignal,
): Promise<PhotoTextLines> {
  return apiFetch<PhotoTextLines>(
    `${scoped()}/library/photos/${encodeURIComponent(imageId)}/text`,
    {},
    signal,
  );
}
