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
  BackupVerifyRequest,
} from '$contracts/ts/libraryWire';

/** Runs and restore points per page. */
export const BACKUP_PAGE_LIMIT = 20;

const GLOBAL = { global: true } as const;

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
    `${globalApi()}/backup/targets/${encodeURIComponent(targetId)}`,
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
    `${globalApi()}/backup/targets/${encodeURIComponent(targetId)}/runs${qs({ cursor, limit: BACKUP_PAGE_LIMIT })}`,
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
    `${globalApi()}/backup/targets/${encodeURIComponent(targetId)}/restore_points${qs({ cursor, limit: BACKUP_PAGE_LIMIT })}`,
    {},
    signal,
    GLOBAL,
  );
}

/** `POST /backup/targets/{id}/run`: a backup now; answers its job. */
export function startBackupRun(targetId: string): Promise<JobRefWire> {
  return apiFetch<JobRefWire>(
    `${globalApi()}/backup/targets/${encodeURIComponent(targetId)}/run`,
    { method: 'POST' },
    undefined,
    GLOBAL,
  );
}

/** How a person starts a verify: restore the copy on a scratch server, or read the repository's data. */
export type BackupVerifyMode = 'restore' | 'check';

/** `POST /backup/targets/{id}/verify`: checks a run (`null`: the newest) by restoring it on a
 *  scratch server (`restore`) or by reading the repository's data (`check`); answers its job. */
export function startBackupVerify(
  targetId: string,
  runId: string | null,
  mode: BackupVerifyMode = 'restore',
): Promise<JobRefWire> {
  const body: BackupVerifyRequest = { run_id: runId, mode };
  return apiFetch<JobRefWire>(
    `${globalApi()}/backup/targets/${encodeURIComponent(targetId)}/verify`,
    { method: 'POST', body: JSON.stringify(body) },
    undefined,
    GLOBAL,
  );
}

/** `POST /backup/restore`: the typed confirmation goes as typed; the server compares it again. */
export function startRestore(body: RestoreRequest): Promise<JobRefWire> {
  return apiFetch<JobRefWire>(
    `${globalApi()}/backup/restore`,
    { method: 'POST', body: JSON.stringify(body) },
    undefined,
    GLOBAL,
  );
}

/** `POST /backup/restore/undo`: goes back to the database kept before the last restore. */
export function undoRestore(): Promise<JobRefWire> {
  return apiFetch<JobRefWire>(
    `${globalApi()}/backup/restore/undo`,
    { method: 'POST' },
    undefined,
    GLOBAL,
  );
}

/** `POST /backup/restore/discard_previous`: frees the database kept before the last restore. */
export function discardPreviousDatabase(): Promise<JobRefWire> {
  return apiFetch<JobRefWire>(
    `${globalApi()}/backup/restore/discard_previous`,
    { method: 'POST' },
    undefined,
    GLOBAL,
  );
}
