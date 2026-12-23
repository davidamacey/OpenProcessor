/**
 * Item reads: crop pages, one crop, its history and source-image context,
 * text search, and the thumbnail URL.
 */
import { apiFetch, qs, scoped } from '$lib/api';
import { sizedPictureUrl } from '$lib/api_images';
import { mapRawCrop, type RawCrop } from '$lib/api_cropMap';
import type {
  Crop,
  CropFilter,
  CropHistoryResponse,
  PaginatedResponse,
} from '$lib/types';
import type { CropLocateResult, CursorPage } from '$lib/types_cursor';
import type { SearchCrop } from '$lib/types_review';

export async function getCrops(
  filter: CropFilter = {},
  cursor: string | null = null,
  signal?: AbortSignal,
): Promise<CursorPage<Crop>> {
  type Raw = Omit<CursorPage<Crop>, 'items' | 'order_method' | 'order_version'> & {
    crops: RawCrop[];
    // A computed order serves the method and version that ranked the page.
    method?: string | null;
    version?: string | null;
  };
  const { crops, method, version, ...page } = await apiFetch<Raw>(
    `${scoped()}/crops${qs({ ...filter, cursor: cursor ?? undefined })}`,
    {},
    signal,
  );
  return {
    ...page,
    items: crops.map(mapRawCrop),
    order_method: method ?? null,
    order_version: version ?? null,
    n_unembedded: page.n_unembedded ?? null,
    hidden: page.hidden ?? null,
    suggested_reprocess: page.suggested_reprocess ?? null,
  };
}

/**
 * `GET {API_PREFIX}/crops/locate` — where one item sits in the list `getCrops` serves for the
 * same filter and sort, with the cursors to load a page at it. One request whatever the depth.
 */
export function locateCrop(
  cropId: string,
  filter: CropFilter = {},
  signal?: AbortSignal,
): Promise<CropLocateResult> {
  return apiFetch<CropLocateResult>(
    `${scoped()}/crops/locate${qs({ ...filter, crop_id: cropId })}`,
    {},
    signal,
  );
}

/**
 * `GET {API_PREFIX}/crops/{id}/history` — the item's label-write history,
 * oldest first. Untyped on the wire beyond `crop_id`/`entries`
 * (`additionalProperties: true`); each entry's other keys are read
 * tolerantly by the caller (`CropHistoryEntry`'s fields are all
 * optional). Used by `CropMetaPanel`'s lazy-on-open history section (G7).
 */
export function getCropHistory(
  cropId: string,
  signal?: AbortSignal,
): Promise<CropHistoryResponse> {
  return apiFetch<CropHistoryResponse>(
    `${scoped()}/crops/${encodeURIComponent(cropId)}/history`,
    {},
    signal,
  );
}

/**
 * Fetch a single crop by id from the authoritative store. Used by the
 * review-page "Back" path so the operator sees what was actually
 * persisted rather than a possibly-stale local snapshot. Endpoint:
 * `GET {API_PREFIX}/crops/{crop_id}`.
 */
export async function getCrop(cropId: string, signal?: AbortSignal): Promise<Crop> {
  const raw = await apiFetch<RawCrop>(
    `${scoped()}/crops/${encodeURIComponent(cropId)}`,
    {},
    signal,
  );
  return mapRawCrop(raw);
}

/**
 * `GET {API_PREFIX}/crops?ids=a,b,c` — exactly these items in this order
 * (the server drops ids it no longer has; max 500 ids). One request for a
 * whole page of known ids, instead of a `getCrop` per id.
 */
export async function getCropsByIds(
  ids: string[],
  signal?: AbortSignal,
): Promise<Crop[]> {
  if (ids.length === 0) return [];
  const raw = await apiFetch<{ crops: RawCrop[] }>(
    `${scoped()}/crops${qs({ ids: ids.join(',') })}`,
    {},
    signal,
  );
  return raw.crops.map(mapRawCrop);
}

/**
 * Free-text semantic search over crops (P2-14). Backend:
 * `GET {API_PREFIX}/search/text`, gated behind the `semantic_search` overlay in
 * `{API_PREFIX}/methods` (see `isSemanticSearchAvailable` in `./strategies`) — a
 * caller must check that gate before rendering a UI that calls this.
 *
 * Mirrors `getReviewQueue`'s response-shape handling: the endpoint
 * returns `{items, total, page, page_size}` with items shaped like other
 * crop payloads plus a similarity score, normalized through `mapRawCrop`
 * so every existing crop-consuming component (CropCard, thumbnails,
 * label actions) keeps working unchanged against a search result.
 *
 * `filter` threads through arbitrary extra query params — same
 * `Record<string, unknown>` convention as `getReviewQueue` — so callers
 * can pass `cluster_uid` (search scoped to one cluster in the Clusters
 * view) or the active review tab/filters (in the Review view)
 * without this function needing to know their shape.
 */
export async function searchCrops(
  q: string,
  page = 1,
  pageSize = 30,
  filter: Record<string, unknown> = {},
  signal?: AbortSignal,
): Promise<PaginatedResponse<SearchCrop>> {
  const raw = await apiFetch<RawSearchPage>(
    `${scoped()}/search/text${qs({ q, page, page_size: pageSize, ...filter })}`,
    {},
    signal,
  );
  return mapSearchPage(raw, page, pageSize);
}

/**
 * "More like this": crops nearest to the stored vector of `cropId`. Backend:
 * `GET {API_PREFIX}/search/similar` (same gate and page shape as `searchCrops`).
 * A crop that is unknown or has no vector is refused 404/409 with a served message.
 */
export async function searchSimilarCrops(
  cropId: string,
  page = 1,
  pageSize = 30,
  filter: Record<string, unknown> = {},
  signal?: AbortSignal,
): Promise<PaginatedResponse<SearchCrop>> {
  const raw = await apiFetch<RawSearchPage>(
    `${scoped()}/search/similar${qs({ crop_id: cropId, page, page_size: pageSize, ...filter })}`,
    {},
    signal,
  );
  return mapSearchPage(raw, page, pageSize);
}

/** A normalized `[x1, y1, x2, y2]` region of a picture. */
export type ImageSearchBox = [number, number, number, number];

/** The picture a query-by-image search ranks by: an upload, or an image already in the project. */
export interface ImageSearchQuery {
  file?: File;
  imageId?: string;
  box?: ImageSearchBox | null;
}

/**
 * Search by a picture. Backend: `POST {API_PREFIX}/search/image` (multipart `image` or `image_id`,
 * optional `box`); same gate, filters and page shape as `searchCrops`.
 */
export async function searchImageCrops(
  query: ImageSearchQuery,
  page = 1,
  pageSize = 30,
  filter: Record<string, unknown> = {},
  signal?: AbortSignal,
): Promise<PaginatedResponse<SearchCrop>> {
  const body = new FormData();
  if (query.file) body.append('image', query.file, query.file.name);
  if (query.imageId) body.append('image_id', query.imageId);
  if (query.box) body.append('box', query.box.join(','));
  const raw = await apiFetch<RawSearchPage>(
    `${scoped()}/search/image${qs({ page, page_size: pageSize, ...filter })}`,
    { method: 'POST', body },
    signal,
    { readOnly: true },
  );
  return mapSearchPage(raw, page, pageSize);
}

type RawSearchItem = RawCrop & {
  semantic_score: number | null;
  score_space?: string | null;
  matched_box_id?: string | null;
  matched_box_stale?: boolean | null;
};
type RawSearchPage = {
  total: number;
  page: number;
  page_size: number;
  items: RawSearchItem[];
  unembedded_in_scope?: number | null;
  source_thumbnail_url?: string;
  space?: string;
  fuse?: string[];
};

function mapSearchPage(
  raw: RawSearchPage,
  page: number,
  pageSize: number,
): PaginatedResponse<SearchCrop> {
  // A crop can be served once per matching box; the result grids key by
  // crop id, so keep the first (best-ranked) hit per id.
  const seen = new Set<string>();
  const hits = (raw.items ?? []).filter((it) => {
    if (seen.has(it.crop_id)) return false;
    seen.add(it.crop_id);
    return true;
  });
  const items: SearchCrop[] = hits.map((it) => {
    const base = mapRawCrop(it);
    return {
      ...base,
      // The backend's `_hydrate_item` (OpenProcessor semantic_search.py) sends
      // the match score as `semantic_score`.
      similarity_score: it.semantic_score ?? 0,
      score_space: it.score_space ?? null,
      // `target=box` only: the region of the item whose vector matched.
      matched_box_id: it.matched_box_id ?? null,
      matched_box_stale: it.matched_box_stale ?? null,
    };
  });
  return {
    items,
    total: raw.total ?? items.length,
    page: raw.page ?? page,
    page_size: raw.page_size ?? pageSize,
    unembedded_in_scope: raw.unembedded_in_scope ?? null,
    source_thumbnail_url: raw.source_thumbnail_url,
    space: raw.space,
    fuse: raw.fuse ?? [],
  };
}

// -- image URL helpers (no fetch — used directly in <img src=...>) -------

export type CropPreviewMode = 'tight' | 'context';

/** The preview's cut, the same for the picture and for the box drawn over it. */
const PREVIEW_PAD: Record<CropPreviewMode, number> = { tight: 0, context: 0.6 };

function previewParams(mode: CropPreviewMode): string {
  return `pad=${PREVIEW_PAD[mode]}`;
}

/** The box alone (`tight`) or with its surroundings (`context`), enlarged by the server so a small
 *  box is legible, from the item's served `preview_url` (it carries the `c` cache key). The picture
 *  is plain: `getPreviewBox` says where the box sits in it. An item the wire served no preview for
 *  has no picture (undefined). */
export function getPreviewUrl(
  previewUrl: string | undefined,
  mode: CropPreviewMode,
): string | undefined {
  return previewUrl === undefined
    ? undefined
    : sizedPictureUrl(previewUrl, { pad: PREVIEW_PAD[mode] });
}

/** The item's box inside the preview of the same `mode`: `[x1, y1, x2, y2]`, each edge a share of
 *  the picture's width or height (`GET /crops/{id}/preview_box`). */
export async function getPreviewBox(
  cropId: string,
  mode: CropPreviewMode,
  signal?: AbortSignal,
): Promise<[number, number, number, number]> {
  const { box } = await apiFetch<{ box: [number, number, number, number] }>(
    `${scoped()}/crops/${encodeURIComponent(cropId)}/preview_box?${previewParams(mode)}`,
    {},
    signal,
  );
  return box;
}

/**
 * The crop thumbnail at `size`, from the served `thumbnail_url` (it carries the `c` cache key,
 * so an edited photo is fetched again). Defaults to 160px: small enough for fast grid scanning
 * of thousands of crops, large enough that colour, shape and texture stay readable. Pass 256-512
 * for click-to-inspect and focused review. The server renders aspect-correct, keeping the box's
 * proportions. An item the wire served no thumbnail for has no picture (undefined).
 */
export function getThumbUrl(
  thumbnailUrl: string | undefined,
  size: number = 160,
): string | undefined {
  return thumbnailUrl === undefined ? undefined : sizedPictureUrl(thumbnailUrl, { size });
}
