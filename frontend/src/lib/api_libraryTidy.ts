/**
 * The library's tidy and in-and-out routes (`{prefix}/library/...`): the clean-up page and its
 * merge, the quarantine, zip exports, the readable folder tree, imports and rules with actions.
 * Wire models are the generated `contracts/ts/libraryWire.ts`; the operation undo is
 * `undoLibraryOperation` of `$lib/api_library`.
 */
import { apiFetch, qs, scoped } from '$lib/api';
import type {
  LibrarySelection,
  Automation,
  AutomationPreview,
  AutomationRuns,
  Automations,
  Cleanup,
  CleanupMergeRequest,
  CleanupMergeResult,
  DuplicateFiles,
  ExportTemplate,
  ExportTemplatePut,
  Imports,
  JobRefWire,
  LibraryOpResponse,
  Quarantine,
  QuarantineRestoreRequest,
  StorageTree,
  ZipEstimate,
  ZipExport,
  ZipExportRequest,
} from '$contracts/ts/libraryWire';

const id = encodeURIComponent;
const PAGE = 100;
/** `GET {L}/cleanup`: the categories, in the order the page shows them. */
export function getCleanup(signal?: AbortSignal): Promise<Cleanup> {
  return apiFetch<Cleanup>(`${scoped()}/library/cleanup`, {}, signal);
}

/** `GET {L}/cleanup/duplicate_files`: files on a watched folder that repeat a stored photo. */
export function getDuplicateFiles(
  cursor: string | null,
  signal?: AbortSignal,
): Promise<DuplicateFiles> {
  return apiFetch<DuplicateFiles>(
    `${scoped()}/library/cleanup/duplicate_files${qs({ cursor, limit: PAGE })}`,
    {},
    signal,
  );
}

/** `POST {L}/cleanup/merge`: keep the best of each stack of near copies; `dry_run` counts only. */
export function postCleanupMerge(body: CleanupMergeRequest): Promise<CleanupMergeResult> {
  return apiFetch<CleanupMergeResult>(`${scoped()}/library/cleanup/merge`, {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

/** `GET {L}/quarantine`: the originals moved aside, newest first. */
export function getQuarantine(
  cursor: string | null,
  signal?: AbortSignal,
): Promise<Quarantine> {
  return apiFetch<Quarantine>(
    `${scoped()}/library/quarantine${qs({ cursor, limit: PAGE })}`,
    {},
    signal,
  );
}

/** `POST {L}/quarantine/restore`: put files back and bring their photos back in. */
export function postQuarantineRestore(
  body: QuarantineRestoreRequest,
): Promise<LibraryOpResponse> {
  return apiFetch<LibraryOpResponse>(`${scoped()}/library/quarantine/restore`, {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

/** `POST {L}/exports/zip/estimate`: the location choices under the library's policy and the size of the zip. */
export function getZipEstimate(
  parts: LibrarySelection[],
  signal?: AbortSignal,
): Promise<ZipEstimate> {
  return apiFetch<ZipEstimate>(
    `${scoped()}/library/exports/zip/estimate`,
    { method: 'POST', body: JSON.stringify({ parts }) },
    signal,
  );
}

/** `POST {L}/exports/zip`: starts one zip of a selection; the job's id is the export id. */
export function postZipExport(body: ZipExportRequest): Promise<JobRefWire> {
  return apiFetch<JobRefWire>(`${scoped()}/library/exports/zip`, {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

/** `GET {L}/exports/template`: the creator, rights, credit and usage terms every export carries. */
export function getExportTemplate(signal?: AbortSignal): Promise<ExportTemplate> {
  return apiFetch<ExportTemplate>(`${scoped()}/library/exports/template`, {}, signal);
}

/** `PUT {L}/exports/template`: save the template as a new revision (409 on a stale one). */
export function putExportTemplate(body: ExportTemplatePut): Promise<ExportTemplate> {
  return apiFetch<ExportTemplate>(`${scoped()}/library/exports/template`, {
    method: 'PUT',
    body: JSON.stringify(body),
  });
}

/** `GET {L}/exports/{export_id}`: the state, size and expiry of one zip. */
export function getZipExport(exportId: string, signal?: AbortSignal): Promise<ZipExport> {
  return apiFetch<ZipExport>(`${scoped()}/library/exports/${id(exportId)}`, {}, signal);
}

/** `GET {L}/storage_tree`: the readable tree of links to uploaded originals. */
export function getStorageTree(signal?: AbortSignal): Promise<StorageTree> {
  return apiFetch<StorageTree>(`${scoped()}/library/storage_tree`, {}, signal);
}

/** `POST {L}/storage_tree/build`: makes or repairs the links; answers the job. */
export function postStorageTreeBuild(): Promise<JobRefWire> {
  return apiFetch<JobRefWire>(`${scoped()}/library/storage_tree/build`, {
    method: 'POST',
  });
}

/** `GET {L}/imports`: the items earlier imports brought in, newest first. */
export function getImports(
  cursor: string | null,
  signal?: AbortSignal,
): Promise<Imports> {
  return apiFetch<Imports>(
    `${scoped()}/library/imports${qs({ cursor, limit: PAGE })}`,
    {},
    signal,
  );
}

/** `GET {L}/automations`: the rules. */
export function listAutomations(
  cursor: string | null,
  signal?: AbortSignal,
): Promise<Automations> {
  return apiFetch<Automations>(
    `${scoped()}/library/automations${qs({ cursor, limit: PAGE })}`,
    {},
    signal,
  );
}

/** `PUT {L}/automations/{rule_id}`: saves a rule as a new revision (the caller names a new rule). */
export function putAutomation(ruleId: string, body: Automation): Promise<Automation> {
  return apiFetch<Automation>(`${scoped()}/library/automations/${id(ruleId)}`, {
    method: 'PUT',
    body: JSON.stringify(body),
  });
}

/** `DELETE {L}/automations/{rule_id}`: removes the rule; what it did stays done. */
export function deleteAutomation(ruleId: string): Promise<void> {
  return apiFetch<void>(`${scoped()}/library/automations/${id(ruleId)}`, {
    method: 'DELETE',
  });
}

/** `POST {L}/automations/{rule_id}/preview`: how many photos the (unsaved) rule would act on now. */
export function previewAutomation(
  ruleId: string,
  body: Automation,
  signal?: AbortSignal,
): Promise<AutomationPreview> {
  return apiFetch<AutomationPreview>(
    `${scoped()}/library/automations/${id(ruleId)}/preview`,
    { method: 'POST', body: JSON.stringify(body) },
    signal,
  );
}

/** `POST {L}/automations/{rule_id}/run`: runs the rule now (202, the job). 409 `job_busy` while a run
 *  of the library's rules goes on; 422 for a rule that is off; 404 for an unknown rule; each carries
 *  a served sentence. */
export function runAutomation(ruleId: string): Promise<JobRefWire> {
  return apiFetch<JobRefWire>(`${scoped()}/library/automations/${id(ruleId)}/run`, {
    method: 'POST',
  });
}

/** `GET {L}/automations/{rule_id}/runs`: what the rule did, newest first. */
export function listAutomationRuns(
  ruleId: string,
  cursor: string | null,
  signal?: AbortSignal,
): Promise<AutomationRuns> {
  return apiFetch<AutomationRuns>(
    `${scoped()}/library/automations/${id(ruleId)}/runs${qs({ cursor, limit: PAGE })}`,
    {},
    signal,
  );
}
