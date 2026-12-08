/**
 * Source images: the served image page (`GET /images`), one image with its items and boxes
 * (`GET /images/{id}`), and the image-only list parameters. Pinned to the vendored OpenAPI by
 * `contract/imagesContract.test.ts`.
 */
import type { BoxTone, Crop, HiddenCounts } from '$lib/types';
import type { SortOption } from '$lib/types_cursor';

export interface ImageBox {
  crop_id: string;
  box_id: string | null;
  kind: 'item' | 'region';
  bbox_norm: [number, number, number, number];
  label: string;
  /** The name of the object in a list: `label`, numbered when the photo holds several with that label. */
  row_name: string;
  label_kind: 'class' | 'proposed' | 'detector' | 'region' | 'none';
  class_name: string | null;
  tone: BoxTone;
  state: string | null;
  locked: boolean;
  lock_label: string | null;
  geometry_revision: number | null;
  /** The detector that found the box; null for a region box, a drawn or moved box and an object with no stored origin. */
  detector: string | null;
  detector_version: string | null;
}

/** One detector of a photo; `id` is the served text to send back, `label` the text to show. */
export interface DetectorView {
  id: string;
  name: string;
  version: string | null;
  label: string;
  n_boxes: number;
}

export interface ImageCounts {
  items: number;
  labeled: number;
  validated: number;
  unlabeled: number;
  in_holdout: number;
}

export interface ImageNearDup {
  group_id: string;
  purpose: 'dedup' | 'leak';
  size: number | null;
  is_representative: boolean | null;
}

export interface ImageInfo {
  image_id: string;
  file_name: string;
  file_url: string;
  width: number | null;
  height: number | null;
  source: string;
  indexed_at: string | null;
  taken_at: string | null;
  location: { latitude: number; longitude: number; precision: string | null } | null;
  dataset_split: string | null;
  in_holdout: boolean;
  near_dup: ImageNearDup | null;
}

/** `GET {API_PREFIX}/images/{id}` — one source image, its counts, every item
 *  detected on it and the boxes to draw. */
export interface ImageDetailResponse {
  image: ImageInfo;
  counts: ImageCounts;
  items: Crop[];
  boxes: ImageBox[];
  detectors: DetectorView[];
  items_truncated: boolean;
}
export type LabelState = 'has_unlabeled' | 'all_labeled' | 'no_items';
/** The served `near_dup` values of `GET /images` and `GET /table`. */
export const NEAR_DUP_FILTERS = [
  'member',
  'representative',
  'none',
  'collapsed',
] as const;
export type NearDupFilter = (typeof NEAR_DUP_FILTERS)[number];

/** The image-only list parameters (`ImageViewQuery`), on top of the shared item filter. */
export interface ImageViewParams {
  source?: string | null;
  in_holdout?: boolean | null;
  near_dup?: NearDupFilter | null;
  label_state?: LabelState | null;
  /** One of the served `sort_options` ids; omitted, the server's default applies. */
  sort?: string | null;
  include_test?: boolean;
  /** Page size, 1 to 200; omitted, the server's default applies. */
  limit?: number;
}

/** One card of `GET /images`: the facts, the served counts and the boxes to draw. */
export interface ImageCardWire {
  image_id: string;
  file_name: string;
  thumbnail_url: string;
  width: number | null;
  height: number | null;
  source: string;
  indexed_at: string | null;
  taken_at: string | null;
  has_location: boolean;
  counts: ImageCounts;
  near_dup: ImageNearDup | null;
  boxes: ImageBox[];
  boxes_truncated: boolean;
}

export type ImageEmptyReason = 'no_images' | 'no_match';

/** `GET {prefix}/images`: one cursored page of the project's images. */
export interface ImagePage {
  items: ImageCardWire[];
  next_cursor: string | null;
  total: number;
  /** `total` stopped at the server's cap. */
  total_capped: boolean;
  /** The count did not finish in time: `total` means nothing. */
  total_unknown: boolean;
  limit: number;
  sort_applied: string;
  sort_options: SortOption[];
  hidden: HiddenCounts;
  empty_reason: ImageEmptyReason | null;
  empty_message: string | null;
}
