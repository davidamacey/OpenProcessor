/**
 * Plate readings of a library photo (`{prefix}/library/photos/{image_id}/identity_text`): the
 * readings of one photo, a person's correction, "not a plate" and a plate drawn by hand.
 * Every write answers the photo's readings again, so the caller shows what the server holds.
 * Wire models are the generated `contracts/ts/libraryWire.ts`. The library's mode is the
 * policy of `$lib/api_identityText`, and the switch lives in the library settings.
 */
import { apiFetch, scoped } from '$lib/api';
import type {
  IdentityTextCorrection,
  IdentityTextDraw,
  PhotoIdentityTextReadings,
} from '$contracts/ts/libraryWire';

const id = encodeURIComponent;
const JSON_HEADERS = { 'content-type': 'application/json' };

const readingsPath = (imageId: string): string =>
  `${scoped()}/library/photos/${id(imageId)}/identity_text`;

/** `GET .../identity_text`: the readings of the photo; 400 `identity_text_off` while plate reading
 *  is off for the library. */
export function getPhotoReadings(
  imageId: string,
  signal?: AbortSignal,
): Promise<PhotoIdentityTextReadings> {
  return apiFetch<PhotoIdentityTextReadings>(readingsPath(imageId), {}, signal);
}

/** `PUT .../identity_text/{box_id}?vehicle_item=`: the text a person says the plate holds, or
 *  one reader's text when the readers disagree. A box id is unique only inside its vehicle. */
export function correctReading(
  imageId: string,
  vehicleItem: string,
  boxId: string,
  body: IdentityTextCorrection,
): Promise<PhotoIdentityTextReadings> {
  return apiFetch<PhotoIdentityTextReadings>(
    `${readingsPath(imageId)}/${id(boxId)}?vehicle_item=${id(vehicleItem)}`,
    { method: 'PUT', headers: JSON_HEADERS, body: JSON.stringify(body) },
  );
}

/** `POST .../identity_text`: a plate the detector missed, drawn on the photo with its text. The
 *  server finds the vehicle the box lies on; 422 `box_outside_vehicle` when it lies on none. */
export function drawReading(
  imageId: string,
  body: IdentityTextDraw,
): Promise<PhotoIdentityTextReadings> {
  return apiFetch<PhotoIdentityTextReadings>(readingsPath(imageId), {
    method: 'POST',
    headers: JSON_HEADERS,
    body: JSON.stringify(body),
  });
}

/** `DELETE .../identity_text/{box_id}?vehicle_item=`: "not a plate"; no later pass makes it again. */
export function rejectReading(
  imageId: string,
  vehicleItem: string,
  boxId: string,
): Promise<PhotoIdentityTextReadings> {
  return apiFetch<PhotoIdentityTextReadings>(
    `${readingsPath(imageId)}/${id(boxId)}?vehicle_item=${id(vehicleItem)}`,
    { method: 'DELETE' },
  );
}
