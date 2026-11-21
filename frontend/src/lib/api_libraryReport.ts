/**
 * The library's metadata report (`{prefix}/library/...`): what the files say about their cameras
 * and times, and the sidecar export. Wire models are the generated `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, scoped } from '$lib/api';
import type {
  JobRefWire,
  MetadataReport,
  SidecarExportRequest,
} from '$contracts/ts/libraryWire';

/** `GET {L}/metadata/report`. */
export function getMetadataReport(signal?: AbortSignal): Promise<MetadataReport> {
  return apiFetch<MetadataReport>(`${scoped()}/library/metadata/report`, {}, signal);
}

/** `POST {L}/sidecars/export`: queue the export of every edited photo; follow `id` with `followJob`. */
export function postSidecarExport(body: SidecarExportRequest): Promise<JobRefWire> {
  return apiFetch<JobRefWire>(`${scoped()}/library/sidecars/export`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(body),
  });
}
