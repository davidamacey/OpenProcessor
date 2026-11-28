/**
 * The photo viewer's chapter 9 routes: the lines of text of a photo with their boxes
 * (`{prefix}/library/photos/{image_id}/text`) and a face drawn by hand
 * (`{prefix}/library/photos/{image_id}/faces`). Wire models are the generated
 * `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, scoped } from '$lib/api';
import type {
  PhotoFaceDrawn,
  PhotoFaceDrawRequest,
  PhotoTextLines,
} from '$contracts/ts/libraryWire';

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

/** `POST {L}/photos/{image_id}/faces`: a face the detector missed, given to a person (existing
 *  or new by name). The answer says whether the face has match data and, when not, why. */
export function drawFace(
  imageId: string,
  body: PhotoFaceDrawRequest,
): Promise<PhotoFaceDrawn> {
  return apiFetch<PhotoFaceDrawn>(
    `${scoped()}/library/photos/${encodeURIComponent(imageId)}/faces`,
    { method: 'POST', body: JSON.stringify(body) },
  );
}
