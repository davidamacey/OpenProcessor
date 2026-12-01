/**
 * The backup routes (`/curation/backup`, `/curation/maintenance`; they belong to no project):
 * the overview of every target, a target's runs and restore points, the acts (back up now, check
 * now, restore, undo, free the previous database) and the server's maintenance state. Wire
 * models are the generated `contracts/ts/libraryWire.ts`.
 */
import { apiFetch, globalApi, qs } from '$lib/api';
import type {
  BackupOverview,
  BackupRuns,
  BackupTarget,
  BackupTargetPatch,
  JobRefWire,
  MaintenanceState,
  RestorePoints,
  RestoreRequest,
  VerifyRequest,
} from '$contracts/ts/libraryWire';

/** Runs and restore points per page. */
export const BACKUP_PAGE_LIMIT = 20;

const GLOBAL = { global: true } as const;

function targetPath(targetId: string): string {
  return `${globalApi()}/backup/targets/${encodeURIComponent(targetId)}`;
}

function post<T>(path: string, body?: unknown): Promise<T> {
  return apiFetch<T>(
    path,
    { method: 'POST', ...(body === undefined ? {} : { body: JSON.stringify(body) }) },
    undefined,
    GLOBAL,
  );
}

/** `GET /maintenance`: the server's maintenance state. Answered even while the server is
 *  offline for a restore. */
export function getMaintenance(signal?: AbortSignal): Promise<MaintenanceState> {
  return apiFetch<MaintenanceState>(`${globalApi()}/maintenance`, {}, signal, GLOBAL);
}

/** `GET /backup`: every target with its served state, the kept database and the maintenance
 *  state. */
export function getBackupOverview(signal?: AbortSignal): Promise<BackupOverview> {
  return apiFetch<BackupOverview>(`${globalApi()}/backup`, {}, signal, GLOBAL);
}

/** `PATCH /backup/targets/{id}`: only the given fields change. */
export function patchBackupTarget(
  targetId: string,
  patch: Partial<BackupTargetPatch>,
): Promise<BackupTarget> {
  return apiFetch<BackupTarget>(
    targetPath(targetId),
    { method: 'PATCH', body: JSON.stringify(patch) },
    undefined,
    GLOBAL,
  );
}

/** `GET /backup/targets/{id}/runs`: the target's runs, newest first, by cursor. */
export function getBackupRuns(
  targetId: string,
  cursor: string | null,
  signal?: AbortSignal,
): Promise<BackupRuns> {
  return apiFetch<BackupRuns>(
    `${targetPath(targetId)}/runs${qs({ cursor, limit: BACKUP_PAGE_LIMIT })}`,
    {},
    signal,
    GLOBAL,
  );
}

/** `GET /backup/targets/{id}/restore_points`: the points a restore can go back to, newest
 *  first, by cursor. */
export function getRestorePoints(
  targetId: string,
  cursor: string | null,
  signal?: AbortSignal,
): Promise<RestorePoints> {
  return apiFetch<RestorePoints>(
    `${targetPath(targetId)}/restore_points${qs({ cursor, limit: BACKUP_PAGE_LIMIT })}`,
    {},
    signal,
    GLOBAL,
  );
}

/** `POST /backup/targets/{id}/run`: a backup now; answers its job. */
export function startBackupRun(targetId: string): Promise<JobRefWire> {
  return post<JobRefWire>(`${targetPath(targetId)}/run`);
}

/** `POST /backup/targets/{id}/verify`: checks a run (`null`: the newest) by restoring it on a
 *  scratch server; answers its job. */
export function startBackupVerify(
  targetId: string,
  runId: string | null,
): Promise<JobRefWire> {
  const body: VerifyRequest = { run_id: runId };
  return post<JobRefWire>(`${targetPath(targetId)}/verify`, body);
}

/** `POST /backup/restore`: the typed confirmation goes as typed; the server compares it again. */
export function startRestore(body: RestoreRequest): Promise<JobRefWire> {
  return post<JobRefWire>(`${globalApi()}/backup/restore`, body);
}

/** `POST /backup/restore/undo`: goes back to the database kept before the last restore. */
export function undoRestore(): Promise<JobRefWire> {
  return post<JobRefWire>(`${globalApi()}/backup/restore/undo`);
}

/** `POST /backup/restore/discard_previous`: frees the database kept before the last restore. */
export function discardPreviousDatabase(): Promise<JobRefWire> {
  return post<JobRefWire>(`${globalApi()}/backup/restore/discard_previous`);
}
