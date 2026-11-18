/**
 * v0.4.0 generic-detector wrappers: seed classes from the detector, the
 * project ingest policy (read, write, cost preview) and the detections
 * summary. Import from `$lib/api_detector` directly; never re-exported from
 * `api.ts` (that would make the two modules circular). Types live in
 * `$lib/types_detector`.
 */
import { apiFetch, qs, scoped } from '$lib/api';
import { ApiError, apiErrorText } from '$lib/api_errors';
import type {
  DetectionsSummary,
  IngestProfileActivateResponse,
  IngestProfileBody,
  IngestProfileCreateRequest,
  IngestProfileDoc,
  IngestProfileSchema,
  IngestProfileValidation,
  IngestPolicy,
  IngestPolicyBody,
  IngestProfileList,
  IngestPolicyPreview,
  IngestPolicyPutResponse,
  IngestPolicyUpdate,
  SeedFromDetectorRequest,
  SeedFromDetectorResponse,
} from '$lib/types_detector';
import type {
  ActiveConfigResponse,
  ActiveRef,
  ConfigActivateRequest,
  ConfigRevisionList,
  ConfigUpdateRequest,
} from '$lib/types_config';
import type { ItemFilterQuery } from '$lib/types_itemFilter';

/** `POST /classes/seed_from_detector`. `dry_run` is always sent explicitly;
 *  `names` / `group` only when set. */
export function seedFromDetector(
  req: SeedFromDetectorRequest & { dry_run: boolean },
  signal?: AbortSignal,
): Promise<SeedFromDetectorResponse> {
  const body: SeedFromDetectorRequest = { dry_run: req.dry_run };
  if (req.names != null) body.names = req.names;
  if (req.group != null && req.group !== '') body.group = req.group;
  return apiFetch<SeedFromDetectorResponse>(
    `${scoped()}/classes/seed_from_detector`,
    { method: 'POST', body: JSON.stringify(body) },
    signal,
  );
}

/** `GET /ingest/policy`. */
export function getIngestPolicy(signal?: AbortSignal): Promise<IngestPolicy> {
  return apiFetch<IngestPolicy>(`${scoped()}/ingest/policy`, {}, signal);
}

/** `PUT /ingest/policy` (409 `revision_conflict`). */
export function putIngestPolicy(
  req: IngestPolicyUpdate,
  signal?: AbortSignal,
): Promise<IngestPolicyPutResponse> {
  return apiFetch<IngestPolicyPutResponse>(
    `${scoped()}/ingest/policy`,
    { method: 'PUT', body: JSON.stringify(req) },
    signal,
  );
}

/** `GET /ingest_profiles/active`: the project's active ingest profile (the
 *  detector an ingest runs; edited through the ingest-profile routes). */
export function getActiveIngestProfile(
  signal?: AbortSignal,
): Promise<ActiveConfigResponse> {
  return apiFetch<ActiveConfigResponse>(`${scoped()}/ingest_profiles/active`, {}, signal);
}

/** `GET /ingest_profiles`: the project's stored ingest profiles, each with
 *  its served `active` flag. */
export function listIngestProfiles(signal?: AbortSignal): Promise<IngestProfileList> {
  return apiFetch<IngestProfileList>(`${scoped()}/ingest_profiles`, {}, signal);
}

/** `POST /ingest_profiles/{name}/activate` (OCC on `expected_active`). A
 *  refusal is a 422 `validation_failed` carrying the served report. */
export function activateIngestProfile(
  name: string,
  body: ConfigActivateRequest,
): Promise<IngestProfileActivateResponse> {
  return apiFetch<IngestProfileActivateResponse>(
    `${scoped()}/ingest_profiles/${encodeURIComponent(name)}/activate`,
    { method: 'POST', body: JSON.stringify(body) },
  );
}

/** `POST /ingest_profiles/active/rollback`: re-activates the served `previous`. */
export function rollbackIngestProfile(body: {
  expected_active: ActiveRef;
}): Promise<ActiveConfigResponse> {
  return apiFetch<ActiveConfigResponse>(`${scoped()}/ingest_profiles/active/rollback`, {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

/** `GET /ingest_profiles/schema`: the served field rows and `max_detectors`. */
export function getIngestProfileSchema(
  signal?: AbortSignal,
): Promise<IngestProfileSchema> {
  return apiFetch<IngestProfileSchema>(`${scoped()}/ingest_profiles/schema`, {}, signal);
}

/** `GET /ingest_profiles/{name}`: the stored profile with its served cost sentences. */
export function getIngestProfile(
  name: string,
  signal?: AbortSignal,
): Promise<IngestProfileDoc> {
  return apiFetch<IngestProfileDoc>(
    `${scoped()}/ingest_profiles/${encodeURIComponent(name)}`,
    {},
    signal,
  );
}

/** `GET /ingest_profiles/{name}/revisions`. */
export function getIngestProfileRevisions(
  name: string,
  signal?: AbortSignal,
): Promise<ConfigRevisionList> {
  return apiFetch<ConfigRevisionList>(
    `${scoped()}/ingest_profiles/${encodeURIComponent(name)}/revisions`,
    {},
    signal,
  );
}

/** `GET /ingest_profiles/{name}/revisions/{revision}`. */
export function getIngestProfileRevision(
  name: string,
  revision: number,
  signal?: AbortSignal,
): Promise<IngestProfileDoc> {
  return apiFetch<IngestProfileDoc>(
    `${scoped()}/ingest_profiles/${encodeURIComponent(name)}/revisions/${encodeURIComponent(String(revision))}`,
    {},
    signal,
  );
}

/** `POST /ingest_profiles` -> 201 the new stored profile (409 `name_conflict`, 422 `validation_failed`). */
export function createIngestProfile(
  req: IngestProfileCreateRequest,
): Promise<IngestProfileDoc> {
  return apiFetch<IngestProfileDoc>(`${scoped()}/ingest_profiles`, {
    method: 'POST',
    body: JSON.stringify(req),
  });
}

/** `PUT /ingest_profiles/{name}`: a new revision. `expected_revision` is the revision the
 *  draft was read at (409 `revision_conflict` carries the current one). */
export function saveIngestProfile(
  name: string,
  req: ConfigUpdateRequest<IngestProfileBody>,
): Promise<IngestProfileDoc> {
  return apiFetch<IngestProfileDoc>(
    `${scoped()}/ingest_profiles/${encodeURIComponent(name)}`,
    { method: 'PUT', body: JSON.stringify(req) },
  );
}

/** `POST /ingest_profiles/validate`: the report and the served cost of a draft; never a write. */
export function validateIngestProfile(
  req: { name: string | null; body: IngestProfileBody },
  forActivation = false,
  signal?: AbortSignal,
): Promise<IngestProfileValidation> {
  return apiFetch<IngestProfileValidation>(
    `${scoped()}/ingest_profiles/validate${qs({ for_activation: forActivation })}`,
    { method: 'POST', body: JSON.stringify(req) },
    signal,
  );
}

/** `POST /ingest/policy/preview`: what the draft would embed among the
 *  detections already stored. Never writes. */
export function previewIngestPolicy(
  body: IngestPolicyBody,
  signal?: AbortSignal,
): Promise<IngestPolicyPreview> {
  return apiFetch<IngestPolicyPreview>(
    `${scoped()}/ingest/policy/preview`,
    { method: 'POST', body: JSON.stringify(body) },
    signal,
  );
}

/** `GET /detections/summary` with the optional shared item filter. */
export function getDetectionsSummary(
  filter: ItemFilterQuery = {},
  signal?: AbortSignal,
): Promise<DetectionsSummary> {
  return apiFetch<DetectionsSummary>(
    `${scoped()}/detections/summary${qs({ ...filter })}`,
    {},
    signal,
  );
}

/** A served `{detail: {error, message, ...}}` refusal of the routes above. */
export interface DetectorErrorDetail {
  error: string;
  message: string;
  /** A served list of refusal reasons. */
  reasons?: string[];
  /** 422 `unknown_detector_names`. */
  unknown_names?: string[];
  /** 409 `revision_conflict`. */
  current_revision?: number;
}

export function detectorErrorDetail(e: unknown): DetectorErrorDetail | null {
  if (!(e instanceof ApiError)) return null;
  const body = e.body;
  if (!body || typeof body !== 'object') return null;
  const detail = (body as { detail?: unknown }).detail;
  if (!detail || typeof detail !== 'object' || Array.isArray(detail)) return null;
  const d = detail as Record<string, unknown>;
  if (typeof d.error !== 'string') return null;
  return {
    ...d,
    message: typeof d.message === 'string' ? d.message : d.error,
  } as DetectorErrorDetail;
}

/** The served refusal as lines to show verbatim: the message, then each
 *  served reason / unknown name. */
export function detectorErrorLines(e: unknown): string[] {
  const d = detectorErrorDetail(e);
  if (d) {
    return [
      d.message,
      ...(d.reasons ?? []),
      ...(d.unknown_names?.length ? [`Unknown: ${d.unknown_names.join(', ')}`] : []),
    ];
  }
  if (e instanceof ApiError && e.detail) return [e.detail];
  return [apiErrorText(e)];
}
