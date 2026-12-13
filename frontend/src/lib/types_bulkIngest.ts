/**
 * Wire types for bulk ingest of a folder or manifest
 * (`{prefix}/ingest/bulk*`). Pinned key-for-key to the vendored OpenAPI by
 * `contract/bulkIngestContract.test.ts`.
 */

import type { StageSkips } from '$lib/processing/skipStages';
import type { S3Location } from '$lib/types_ingestSources';

export type BulkIngestStatus =
  | 'queued'
  | 'running'
  | 'cancelling'
  | 'completed'
  | 'completed_with_errors'
  | 'failed'
  | 'cancelled'
  | 'interrupted';

export type BulkSourceKind = 'folder' | 'manifest' | 'queue';

/** `GET /ingest/bulk/config`: where a source may live and the run bounds. */
export interface BulkIngestConfig {
  source_roots: string[];
  default_extensions: string[];
  default_batch_size: number;
  default_concurrency: number;
  max_batch_size: number;
  max_concurrency: number;
  preview: BulkPreviewConfig;
}

/** Served bounds of a preview and the measured figures its estimate uses. */
export interface BulkPreviewConfig {
  max_files: number;
  max_seconds: number;
  header_sample: number;
  rates: PreviewRate[];
  embeddings_per_image: PreviewMeasured;
  /** The document the figures are measured in (named per figure by `source_section`). */
  source_document: string;
}

export interface PreviewRate {
  route: 'cpu_small' | 'gpu_large';
  images_per_s: number;
  source_section: string;
  measured_on: string;
}

export interface PreviewMeasured {
  value: number;
  unit: string;
  source_section: string;
  measured_on: string;
}

/** `POST /ingest/bulk/preview`: exactly one of `folder`, `manifest`, `s3`, `source_id`. */
export interface BulkPreviewRequest {
  folder?: string | null;
  manifest?: string | null;
  s3?: S3Location | null;
  source_id?: string | null;
  extensions?: string[] | null;
}

export interface PreviewExtension {
  files: number;
  bytes: number;
}

export interface PreviewMegapixels {
  sampled: number;
  unreadable: number;
  /** Bucket label (`<1`, `1-3`, `3-8`, `8-16`, `16-24`, `24+` megapixels) to count. */
  histogram: Record<string, number>;
}

export interface PreviewEstimate {
  basis: 'megapixel_sample' | 'rate_range';
  duration_s_min: number;
  duration_s_max: number;
  vectors: number;
}

export type PreviewStopReason = 'file_cap' | 'time_cap' | 'cancelled';

export interface BulkPreview {
  project: string;
  kind: 'folder' | 'manifest' | 's3';
  target: string;
  extensions: string[];
  files: number;
  total_bytes: number;
  by_extension: Record<string, PreviewExtension>;
  megapixels: PreviewMegapixels;
  estimate: PreviewEstimate;
  /** A cap or a cancel ended the walk: every figure is a lower bound. */
  partial: boolean;
  stop_reason?: PreviewStopReason | null;
  unreadable_dirs: number;
  unreadable_samples: string[];
  symlinks_skipped: number;
  missing: number;
  outside_roots: number;
  unreadable_files: number;
}

/** `POST /ingest/bulk`: exactly one of `folder`, `manifest`, `s3` and `source_id`. */
export interface BulkIngestRequest {
  folder?: string | null;
  manifest?: string | null;
  s3?: S3Location | null;
  source_id?: string | null;
  source?: string;
  extensions?: string[] | null;
  batch_size?: number;
  concurrency?: number;
  stages?: StageSkips | null;
}

export interface BulkSource {
  kind: BulkSourceKind;
  /** A folder or manifest path; for a `queue` source the id of the registered source. */
  path: string;
  extensions: string[];
  /** What to show for a registered source (its name and location). */
  label?: string | null;
}

export interface BulkOptions {
  source_tag: string;
  batch_size: number;
  concurrency: number;
  stages?: StageSkips;
}

export interface BulkIngestProgress {
  discovered: number;
  discovery_complete: boolean;
  skipped: number;
  ingested: number;
  duplicates: number;
  failed: number;
  processed: number;
  crops_indexed: number;
  n_embedded: number;
  n_not_embedded: number;
  n_embed_failed: number;
  in_flight: number;
  /** Files waiting to be sent again after a transient failure (no attempt used). */
  waiting: number;
  /** Entries discovery could not read (broken links, unreadable files). */
  unreadable: number;
  /** A few relative paths of those entries. */
  unreadable_samples: string[];
  images_per_s?: number | null;
  images_per_s_recent?: number | null;
  eta_s?: number | null;
  elapsed_s?: number | null;
}

export interface BulkIngestRun {
  project: string;
  run_id: string;
  status: BulkIngestStatus;
  resumed?: boolean;
  source: BulkSource;
  options: BulkOptions;
  progress: BulkIngestProgress;
  stage_s?: Record<string, number>;
  /** The stage timers could not be read, so an empty `stage_s` does not mean no time was spent. */
  stage_s_unavailable?: boolean;
  /** Photos per decode route (`gpu`, or `cpu_<reason>` for a photo that took the CPU path). */
  decode_routes?: Record<string, number>;
  attempts?: number;
  /** What the run allows now (served): cancel while live, resume once stopped with work left. */
  can_cancel: boolean;
  can_resume: boolean;
  /** A cancel was asked for and the run has not stopped yet. */
  cancel_requested?: boolean;
  error?: string | null;
  started_at?: string | null;
  finished_at?: string | null;
  /** Seconds to wait before the next read; null once the run is over. */
  poll_after_s?: number | null;
}

export interface BulkIngestList {
  items: BulkIngestRun[];
  total: number;
  page: number;
  page_size: number;
}

export interface BulkIngestFailure {
  path: string;
  error: string;
  error_kind: string;
}

export interface BulkIngestFailurePage {
  items: BulkIngestFailure[];
  total: number;
  next_cursor: string | null;
  limit: number;
}
