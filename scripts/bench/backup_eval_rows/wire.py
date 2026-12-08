"""Every route, wire field and fixed name the chapter 11 kit reads, in one place (lane EK11).

The routes and the maintenance file are those of ``chapters/11_lanes/INTERFACE.md`` sections 5 to 8 and the
library, jobs and training routes that exist at the merge base. The backup wire models' field names are fixed by
the wire-model lane after this was written: the coordinator re-checks every name marked "wire model" against
``contracts/ts/libraryWire.ts`` at the stage 0 merge, and a name that moved is changed here only.
"""

from __future__ import annotations

from typing import Final


# --- global routes (prefix /curation, no project): INTERFACE section 7 ----------------------------------------
BACKUP: Final = '/backup'
TARGET_RUN: Final = '/backup/targets/{target_id}/run'
TARGET_RUNS: Final = '/backup/targets/{target_id}/runs'
MAINTENANCE: Final = '/maintenance'
TARGET_POINTS: Final = '/backup/targets/{target_id}/restore_points'
RESTORE: Final = '/backup/restore'
RESTORE_UNDO: Final = '/backup/restore/undo'
RESTORE_DISCARD: Final = '/backup/restore/discard_previous'
JOB: Final = '/jobs/{job_id}'
TARGET_VERIFY: Final = '/backup/targets/{target_id}/verify'

# --- project routes (prefix /curation/projects/<slug>) -------------------------------------------------------
TRASH: Final = '/library/photos/trash'
TRASH_LIST: Final = '/library/trash'
ALBUMS: Final = '/library/albums'
TRAIN_START: Final = '/train/start'
EXPORT_DATASETS: Final = (
    '/export/datasets'  # GET: every materialized dataset version, {datasets, count}
)
EXPORT_YOLO: Final = '/export/yolo'  # POST: the multi-class dataset export a training run reads
STORAGE_TREE: Final = '/library/storage_tree'
AUTOMATION: Final = '/library/automations/{rule_id}'
AUTOMATION_PREVIEW: Final = '/library/automations/{rule_id}/preview'
AUTOMATION_RUNS: Final = '/library/automations/{rule_id}/runs'
TRASH_EMPTY: Final = '/library/trash/empty'

# --- field names of the wire models ------------------------------------------------------------------------------
JOB_ID: Final = 'id'  # JobRefWire.id, as the chapter 9 kit reads it
TARGETS: Final = 'targets'  # BackupOverview.targets (wire model)
TARGET_ID: Final = 'target_id'  # BackupTarget.target_id (wire model)
TARGET_NAME: Final = 'name'  # BackupTarget.name (wire model)
RUNS_LIST: Final = 'runs'  # BackupRuns.runs (wire model)
LEVEL: Final = 'level'  # MaintenanceState.level (wire model)
LEVEL_OFF: Final = 'off'
KEPT_DATABASE: Final = 'kept_database'  # BackupOverview.kept_database (wire model)
POINTS_LIST: Final = 'points'  # RestorePoints.points (wire model)
RUN_ID: Final = 'run_id'  # BackupRun.run_id and RestorePoint.run_id (wire model)
CONFIRM_PHRASE: Final = 'confirm_phrase'  # RestorePoint.confirm_phrase (wire model)
LEVEL_READ_ONLY: Final = 'read_only'
LEVEL_OFFLINE: Final = 'offline'
MAINTENANCE_ERROR: Final = 'maintenance'  # the 503 body's "error", INTERFACE section 5
TARGET_STATE: Final = 'state'  # BackupTarget.state (wire model)
BUCKET_VERSIONING: Final = 'bucket_versioning'  # BackupTarget.bucket_versioning (wire model)
RUN_ERROR_CODE: Final = 'error_code'  # BackupRun.error_code
RUN_KIND: Final = 'kind'  # BackupRun.kind
KIND_VERIFY: Final = (
    'verify'  # BackupRunKind: the run a verify job writes (its own verified_at stays null)
)
RUN_VERIFY: Final = 'verify'  # BackupRun.verify (BackupVerifyResult)
VERIFY_PASSED: Final = 'passed'  # BackupVerifyResult.passed
VERIFY_ERROR_CODE: Final = 'error_code'  # BackupVerifyResult.error_code
VERIFY_READ_SUBSET: Final = (
    'read_subset'  # BackupVerifyResult.read_subset: the share "n/t" a check read
)
VERIFY_MISMATCH: Final = 'verify_mismatch'  # the error code of a check that found damage
VERIFY_MODE: Final = 'mode'  # BackupVerifyRequest.mode
MODE_CHECK: Final = 'check'  # BackupVerifyMode: read the repository's data, restore nothing

# --- the maintenance file and its journal (INTERFACE sections 5 and 6) ----------------------------------------
STATE_FILE: Final = '/var/lib/openprocessor/maintenance/state.json'
MAINTENANCE_STATE: Final = 'state'  # MaintenanceFile.state
JOURNAL: Final = 'journal'  # MaintenanceFile.journal
JOURNAL_STEP: Final = 'step'  # RestoreJournal.step
SWAP_STEPS: Final = tuple(range(1, 12))  # the eleven steps of INTERFACE section 6, "Restore"
RENAME_DONE_STEP: Final = (
    4  # the live database is renamed away; step 5 renames the restored one into place
)

# --- the backup run row and its manifest (INTERFACE section 3; the manifest's key names are the run lane's) ---
MANIFEST_ROW_COUNTS: Final = 'row_counts'  # manifest.row_counts: {table: exact count}

# --- paths and services inside the stack -------------------------------------------------------------------------
# where docker-compose.yml mounts openprocessor-store in api and backup-worker
STORE_ROOT_IN_STACK: Final = '/data/store'
SCRATCH_IN_STACK: Final = '/var/lib/openprocessor/scratch/backup'  # INTERFACE section 9
READABLE_IN_SNAPSHOT: Final = (
    f'{STORE_ROOT_IN_STACK}/readable'  # sources.READABLE_FOLDER, pinned by a test
)
DEFAULT_TARGET: Final = 'local'  # the place `backup init` makes (scripts/backup/cli.py cmd_init)
BACKUP_CLI: Final = (
    'python',
    '-m',
    'scripts.backup.cli',
)  # the server half of ./openprocessor backup
DB_SERVICE: Final = 'postgres'
DB_SUPERUSER: Final = 'op_super'  # docker-compose.yml, postgres POSTGRES_USER
DB_NAME: Final = 'openprocessor'
WORKER_SERVICE: Final = 'backup-worker'
API_SERVICE: Final = 'api'
