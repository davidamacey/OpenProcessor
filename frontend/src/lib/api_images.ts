/**
 * Source images: the gallery (`GET {prefix}/images`, a cursored page of whole images with their
 * served counts and boxes), one image with its items and served boxes, and the URL of its pixels.
 * Types in `$lib/types_images`.
 */
import { apiFetch, qs, resolveApiUrl, scoped } from '$lib/api';
import { mapRawCrop, type RawCrop } from '$lib/api_cropMap';
import type { Crop } from '$lib/types';
import type { ItemFilterQuery } from '$lib/types_itemFilter';
import type { ImageLocate, ItemCreateBody, ItemCreatedWire } from '$lib/types_editor';
import type { ImageDetailResponse, ImagePage, ImageViewParams } from '$lib/types_images';

/** `GET /images`: the shared item filter plus the image-only parameters, one page at `cursor`. */
export function listImages(
  query: ItemFilterQuery & ImageViewParams,
  cursor: string | null,
  signal?: AbortSignal,
): Promise<ImagePage> {
  return apiFetch<ImagePage>(`${scoped()}/images${qs({ ...query, cursor })}`, {}, signal);
}

/**
 * `GET {API_PREFIX}/images/{id}` — one source image: its facts, its counts,
 * every item detected on it (siblings included) and the boxes to draw. The
 * pixels are `getImageFileUrl`; `SourceImageOverlay` draws over them.
 */
export async function getImage(
  imageId: string,
  signal?: AbortSignal,
): Promise<ImageDetailResponse> {
  type Raw = Omit<ImageDetailResponse, 'items'> & { items: RawCrop[] };
  const raw = await apiFetch<Raw>(
    `${scoped()}/images/${encodeURIComponent(imageId)}`,
    {},
    signal,
  );
  return { ...raw, items: raw.items.map(mapRawCrop) };
}

/**
 * A served picture URL (it carries the `c` cache key) with size parameters added or replaced.
 * The URL itself is never built here: it always comes from the wire, so an edited photo's new
 * `c` reaches the browser and the old cached picture is not shown.
 */
export function sizedPictureUrl(
  served: string,
  params: Record<string, string | number>,
): string {
  const [path = '', query = ''] = served.split('?', 2);
  const u = new URLSearchParams(query);
  for (const [k, v] of Object.entries(params)) u.set(k, String(v));
  const q = u.toString();
  return resolveApiUrl(q ? `${path}?${q}` : path);
}

/**
 * The clean source pixels of an image from its served `file_url`, shrunk to ~`maxDim`px on the
 * longest side so a review view does not pull 2+ MB per open. Nothing is drawn on them:
 * `SourceImageOverlay` draws the served boxes.
 */
export function getImageFileUrl(fileUrl: string, maxDim: number = 1280): string {
  return sizedPictureUrl(fileUrl, { max_dim: maxDim });
}

/**
 * Asks again for a picture URL that an `<img>` failed to load, uncached, so the caller can read
 * the status, `Retry-After` and typed error body the `error` event does not carry. Rejects only
 * when the server cannot be reached.
 */
export function probePicture(url: string): Promise<Response> {
  return fetch(url, { cache: 'no-store' });
}

/**
 * `POST {API_PREFIX}/images/{id}/items` — a drawn box becomes an item with the named class.
 * Retrying with the same `request_id` returns the first item instead of a second.
 */
export async function createImageItem(
  imageId: string,
  body: ItemCreateBody,
  signal?: AbortSignal,
): Promise<ItemCreatedWire<Crop>> {
  const raw = await apiFetch<ItemCreatedWire<RawCrop>>(
    `${scoped()}/images/${encodeURIComponent(imageId)}/items`,
    { method: 'POST', body: JSON.stringify(body) },
    signal,
  );
  return { ...raw, item: mapRawCrop(raw.item) };
}

/**
 * `GET {API_PREFIX}/images/locate` — where `target_image_id` sits in the gallery order of `query`, with
 * the cursors of the page that starts at it and of the page after.
 */
export function locateImage(
  query: ItemFilterQuery & ImageViewParams,
  target_image_id: string,
  signal?: AbortSignal,
): Promise<ImageLocate> {
  return apiFetch<ImageLocate>(
    `${scoped()}/images/locate${qs({ ...query, target_image_id })}`,
    {},
    signal,
  );
}

/** The served thumbnail of an image, `size` pixels on the longest edge (32 to 512). */
export function getImageThumbUrl(thumbnailUrl: string, size: number = 160): string {
  return sizedPictureUrl(thumbnailUrl, { size });
}
