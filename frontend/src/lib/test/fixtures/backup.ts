/**
 * Served-shape fixtures of the backup screens (`GET /backup`, restore points, runs): the
 * examples of the wire models in `contracts/ts/libraryWire.ts` with the words a server would
 * send. A test overrides any field it cares about.
 */
import type {
  BackupOverview,
  BackupRun,
  BackupTarget,
  KeptDatabase,
  MaintenanceState,
  RestorePoint,
} from '$contracts/ts/libraryWire';

export const TARGET_ID = '7c1e5a40-92d3-4b6f-8a1c-5e0d2f9b3a64';
export const RUN_ID = '2b9f6d18-4c07-4e35-a3d1-8f6e0c7b5d92';

export function testRestorePoint(over: Partial<RestorePoint> = {}): RestorePoint {
  return {
    run_id: RUN_ID,
    taken_at: '2026-11-30T03:09:00Z',
    label: 'Monday 30 November 2026, 03:09',
    size_bytes: 48_000_000_000,
    verified: true,
    verified_at: '2026-11-30T03:41:00Z',
    confirm_phrase: 'restore',
    estimate_minutes: 25,
    lost_by_restoring:
      'About 120 photos and 40 decisions you added since this copy was made.',
    while_running:
      'Your library can be looked at but not changed while the copy is put back, and for a short time it is not available at all.',
    summary: '52,310 photos, 1,204 faces named, 3 trained models.',
    note: '',
    ...over,
  };
}

export function testKeptDatabase(over: Partial<KeptDatabase> = {}): KeptDatabase {
  return {
    run_id: RUN_ID,
    created_at: '2026-11-30T04:00:00Z',
    size_bytes: 31_000_000_000,
    sentence: 'Your library before the restore is still on this server.',
    undo_message: 'Undoing puts your library back as it was just before the restore.',
    discard_message:
      'Freeing the space deletes the library as it was before the restore.',
    lost_by_undo: 'About 120 photos and 40 decisions you added since the restore.',
    ...over,
  };
}

export function testRun(over: Partial<BackupRun> = {}): BackupRun {
  return {
    run_id: RUN_ID,
    target_id: TARGET_ID,
    kind: 'backup',
    status: 'succeeded',
    tone: 'ok',
    started_at: '2026-11-30T03:00:00Z',
    finished_at: '2026-11-30T03:09:00Z',
    bytes_added: 184_000_000,
    error_code: null,
    message: 'Backed up 52,310 photos and what you decided about them.',
    verified_at: '2026-11-30T03:41:00Z',
    verify: null,
    forgotten: false,
    job_id: null,
    ...over,
  };
}

export function testTarget(over: Partial<BackupTarget> = {}): BackupTarget {
  return {
    target_id: TARGET_ID,
    name: 'local',
    display_name: 'This server',
    kind: 'local',
    repository: '/backup/local/repository',
    place_label: 'A folder on this server',
    enabled: true,
    state: 'state-served',
    tone: 'ok',
    state_message: 'Backed up 9 minutes ago. A restore test last passed 2 days ago.',
    copies_unavailable: null,
    see_runs_label: null,
    primary_act: 'run',
    schedule: { time_zone: 'Europe/Lisbon', schedule_hour: 3, every_hours: 24 },
    retention: { keep_daily: 14, keep_weekly: 8, keep_monthly: 12 },
    includes: {
      originals: false,
      state_files: true,
      promoted_models: true,
      install_files: false,
      sources: [],
    },
    verify_every_days: 7,
    warnings: [],
    not_included: ['Thumbnails are made again when you look at a photo.'],
    last_run: testRun(),
    last_success_at: '2026-11-30T03:09:00Z',
    last_verified_at: '2026-11-30T03:41:00Z',
    next_due_at: '2026-12-01T03:00:00Z',
    bytes_total: 48_000_000_000,
    bucket_versioning: null,
    bucket_versioning_message: null,
    ...over,
  };
}

export const OPEN_SERVER: MaintenanceState = {
  level: 'off',
  reason: null,
  run_id: null,
  step: 0,
  steps_total: 0,
  label: '',
  message: '',
  since: null,
};

export function testOverview(over: Partial<BackupOverview> = {}): BackupOverview {
  return {
    targets: [testTarget()],
    kept_database: null,
    maintenance: OPEN_SERVER,
    add_target_hint:
      'To add a place to back up to, run this on the server with your own name and place.',
    add_target_command: './openprocessor backup target add NAME --repository URL',
    time_zones: ['UTC', 'Europe/Lisbon'],
    ...over,
  };
}
