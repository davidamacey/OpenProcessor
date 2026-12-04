import { beforeEach, describe, expect, it, vi } from 'vitest';
import { API_PREFIX } from '$lib/api';
import {
  discardPreviousDatabase,
  getBackupOverview,
  getBackupRuns,
  getMaintenance,
  getRestorePoints,
  patchBackupTarget,
  startBackupRun,
  startBackupVerify,
  startRestore,
  undoRestore,
} from '$lib/api_backup';

const fetchMock = vi.fn();
const json = (body: unknown, status = 200): Response =>
  new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json' },
  });
const call = (n = 0) => {
  const [url, init] = fetchMock.mock.calls[n] as [string, RequestInit | undefined];
  const u = new URL(url, 'http://x');
  return {
    path: u.pathname,
    query: Object.fromEntries(u.searchParams),
    method: (init?.method ?? 'GET').toUpperCase(),
    body: init?.body ? (JSON.parse(String(init.body)) as unknown) : undefined,
  };
};

beforeEach(() => {
  fetchMock.mockReset();
  fetchMock.mockImplementation(() => Promise.resolve(json({})));
  vi.stubGlobal('fetch', fetchMock);
});

describe('the backup routes', () => {
  it('reads the overview and the maintenance state without a project', async () => {
    await getBackupOverview();
    await getMaintenance();
    expect(call(0)).toMatchObject({ path: `${API_PREFIX}/backup`, method: 'GET' });
    expect(call(1)).toMatchObject({ path: `${API_PREFIX}/maintenance`, method: 'GET' });
  });

  it('patches only the given fields of a target', async () => {
    await patchBackupTarget('t 1', { enabled: false, keep_daily: 7 });
    expect(call()).toMatchObject({
      path: `${API_PREFIX}/backup/targets/t%201`,
      method: 'PATCH',
      body: { enabled: false, keep_daily: 7 },
    });
  });

  it('pages the runs and the restore points by the served cursor', async () => {
    await getBackupRuns('t1', 'c9');
    await getRestorePoints('t1', null);
    expect(call(0)).toMatchObject({
      path: `${API_PREFIX}/backup/targets/t1/runs`,
      query: { cursor: 'c9', limit: '20' },
    });
    const second = call(1);
    expect(second.path).toBe(`${API_PREFIX}/backup/targets/t1/restore_points`);
    expect(second.query).toEqual({ limit: '20' });
  });

  it('starts a backup, and a check of a run or of the newest', async () => {
    await startBackupRun('t1');
    await startBackupVerify('t1', null);
    await startBackupVerify('t1', 'r7');
    await startBackupVerify('t1', null, 'check');
    expect(call(0)).toMatchObject({
      path: `${API_PREFIX}/backup/targets/t1/run`,
      method: 'POST',
    });
    expect(call(1).body).toEqual({ run_id: null, mode: 'restore' });
    expect(call(2).body).toEqual({ run_id: 'r7', mode: 'restore' });
    expect(call(3).body).toEqual({ run_id: null, mode: 'check' });
  });

  it('sends the restore, its undo and the discard to their routes', async () => {
    await startRestore({
      target_id: 't1',
      run_id: 'r7',
      confirm: 'Monday 30 November 2026',
    });
    await undoRestore();
    await discardPreviousDatabase();
    expect(call(0)).toMatchObject({
      path: `${API_PREFIX}/backup/restore`,
      method: 'POST',
      body: { target_id: 't1', run_id: 'r7', confirm: 'Monday 30 November 2026' },
    });
    expect(call(1)).toMatchObject({ path: `${API_PREFIX}/backup/restore/undo` });
    expect(call(2)).toMatchObject({
      path: `${API_PREFIX}/backup/restore/discard_previous`,
    });
  });
});
