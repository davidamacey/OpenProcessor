/**
 * Served-shape fixtures of the backup screens (`GET /backup`, restore points, runs): the
 * examples of the wire models in `contracts/ts/libraryWire.ts` with the words a server would
 * send. A test overrides any field it cares about.
 */
import type { KeptDatabase, RestorePoint } from '$contracts/ts/libraryWire';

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
    confirm_phrase: 'Monday 30 November 2026, 03:09',
    estimate_minutes: 25,
    changes_since: 'About 120 photos and 40 decisions more than then.',
    summary: '52,310 photos, 1,204 faces named, 3 trained models.',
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
    ...over,
  };
}
