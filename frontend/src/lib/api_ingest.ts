/**
 * Ingest status, region drain, path lookup, upload and batch ingest
 * (`/ingest/*`).
 */
import { apiFetch, assertNonEmptyBatch, scoped } from '$lib/api';
import type { UploadProgress } from '$lib/api_xhr';
import type { WithSkips } from '$lib/processing/skipStages';
import type {
  CurationBatchIngestResponse,
  DirectUploadFinishRequest,
  DirectUploadFinishResponse,
  DirectUploadSignRequest,
  DirectUploadSignResponse,
  IngestBatchRequest,
  IngestConfigResponse,
  IngestRegionDrainResponse,
  IngestStatusResponse,
} from '$contracts/ts/curationWire';
import type {
  IngestPathLookupResponse,
  IngestUploadRequest,
} from '$lib/ingest/clientTypes';

// ===========================================================================
// Ingest ({API_PREFIX}/ingest/*) — bring images into the pool.
// Ingest UI plan §B.2.

export function getIngestStatus(signal?: AbortSignal): Promise<IngestStatusResponse> {
  return apiFetch<IngestStatusResponse>(`${scoped()}/ingest/status`, {}, signal);
}

export function getRegionDrain(signal?: AbortSignal): Promise<IngestRegionDrainResponse> {
  return apiFetch<IngestRegionDrainResponse>(
    `${scoped()}/ingest/region_drain`,
    {},
    signal,
  );
}

export function ingestPathLookup(
  ids: string[],
  signal?: AbortSignal,
): Promise<IngestPathLookupResponse> {
  return apiFetch<IngestPathLookupResponse>(
    `${scoped()}/ingest/path_lookup`,
    { method: 'POST', body: JSON.stringify({ image_paths: ids }) },
    signal,
  );
}

/**
 * `POST {API_PREFIX}/ingest/upload` — multipart. The browser must set its
 * own `Content-Type` boundary; see the `apiFetch` FormData carve-out above.
 */
export function ingestUpload(
  req: IngestUploadRequest,
  signal?: AbortSignal,
  onProgress?: UploadProgress,
): Promise<CurationBatchIngestResponse> {
  const fd = new FormData();
  for (const f of req.files) fd.append('images', f, f.name);
  fd.append('image_paths', JSON.stringify(req.identifiers));
  fd.append('source', req.source);
  if (req.stages) fd.append('stages', JSON.stringify(req.stages));
  return apiFetch<CurationBatchIngestResponse>(
    `${scoped()}/ingest/upload`,
    { method: 'POST', body: fd },
    signal,
    onProgress ? { onUploadProgress: onProgress } : {},
  );
}

/** `POST {API_PREFIX}/uploads/direct`: presigned POST forms and PUT part URLs for the bucket. */
export function signDirectUpload(
  req: DirectUploadSignRequest,
  signal?: AbortSignal,
): Promise<DirectUploadSignResponse> {
  return apiFetch<DirectUploadSignResponse>(
    `${scoped()}/uploads/direct`,
    { method: 'POST', body: JSON.stringify(req) },
    signal,
  );
}

/** `POST {API_PREFIX}/uploads/direct/{upload_id}/finish`: the files are in the bucket, ingest them. */
export function finishDirectUpload(
  uploadId: string,
  req: WithSkips<DirectUploadFinishRequest>,
  signal?: AbortSignal,
): Promise<DirectUploadFinishResponse> {
  return apiFetch<DirectUploadFinishResponse>(
    `${scoped()}/uploads/direct/${encodeURIComponent(uploadId)}/finish`,
    { method: 'POST', body: JSON.stringify(req) },
    signal,
  );
}

export async function ingestBatch(
  req: Pick<IngestBatchRequest, 'items'> & Partial<IngestBatchRequest>,
  signal?: AbortSignal,
): Promise<CurationBatchIngestResponse> {
  assertNonEmptyBatch('ingest', req.items);
  return apiFetch<CurationBatchIngestResponse>(
    `${scoped()}/ingest/batch`,
    { method: 'POST', body: JSON.stringify(req) },
    signal,
  );
}

/**
 * Typed ingest capability + limits, actually enforced by
 * `/ingest/upload`/`/ingest/batch`/`/ingest/region_drain`.
 */
export function getIngestConfig(signal?: AbortSignal): Promise<IngestConfigResponse> {
  return apiFetch<IngestConfigResponse>(`${scoped()}/ingest/config`, {}, signal);
}
