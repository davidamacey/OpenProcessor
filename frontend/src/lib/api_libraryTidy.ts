/**
 * The library's tidy and in-and-out routes (`{prefix}/library/...`): the clean-up page and its
 * merge, the quarantine, zip exports, the readable folder tree, imports and rules with actions.
 * Wire models are the generated `contracts/ts/libraryWire.ts`; the operation undo is
 * `undoLibraryOperation` of `$lib/api_library`.
 */
import { apiFetch, qs, scoped } from '$lib/api';
import type {
  Cleanup,
  CleanupMergeRequest,
  DuplicateFiles,
  JobRefWire,
  LibraryOpResponse,
  Quarantine,
  QuarantineRestoreRequest,
  StorageTree,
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
export function postCleanupMerge(body: CleanupMergeRequest): Promise<LibraryOpResponse> {
  return apiFetch<LibraryOpResponse>(`${scoped()}/library/cleanup/merge`, {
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

/** `POST {L}/exports/zip`: starts one zip of a selection; answers the job that writes it. */
export function postZipExport(body: ZipExportRequest): Promise<JobRefWire> {
  return apiFetch<JobRefWire>(`${scoped()}/library/exports/zip`, {
    method: 'POST',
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

/** The project's location policy, which caps what a zip may keep of where photos were taken
 *  (`GET {prefix}/location_policy`). */
export interface LocationPolicyView {
  location_policy: 'drop' | 'store_coarse' | 'store';
  revision: number;
}

export function getLocationPolicy(signal?: AbortSignal): Promise<LocationPolicyView> {
  return apiFetch<LocationPolicyView>(`${scoped()}/location_policy`, {}, signal);
}
