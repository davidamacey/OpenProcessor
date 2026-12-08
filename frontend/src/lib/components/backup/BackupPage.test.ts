import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { ApiError } from '$lib/api_errors';
import { mountUi } from '$lib/test/mountUi';
import {
  OPEN_SERVER,
  TARGET_ID,
  testKeptDatabase,
  testOverview,
  testTarget,
} from '$lib/test/fixtures/backup';
import { maintenance } from '$stores/maintenance.svelte';
import { toastStore } from '$stores/toast.svelte';
import * as api from '$lib/api_backup';
import * as jobs from '$lib/jobs/followJob';
import BackupPage from './BackupPage.svelte';

vi.mock('$lib/api_backup', async (original) => ({
  ...(await original<typeof import('$lib/api_backup')>()),
  getBackupOverview: vi.fn(),
  getRestorePoints: vi.fn(),
  getBackupRuns: vi.fn(),
  startBackupRun: vi.fn(),
  startBackupVerify: vi.fn(),
  patchBackupTarget: vi.fn(),
  undoRestore: vi.fn(),
  discardPreviousDatabase: vi.fn(),
}));
vi.mock('$lib/jobs/followJob', () => ({ followJob: vi.fn() }));

const job = (id = 'job-1', label = 'Backup') => ({
  kind: 'backup_run',
  kind_label: label,
  id,
  label,
  started_at: null,
});
const empty = { next_cursor: null, total: 0, total_capped: false, total_unknown: false };
const settle = async () => {
  for (let i = 0; i < 3; i++) await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const byId = (id: string) =>
  document.querySelector<HTMLButtonElement>(`[data-testid="${id}"]`)!;
const toasts = () => toastStore.toasts.map((m) => m.text);

beforeEach(() => {
  vi.mocked(api.getBackupOverview).mockReset().mockResolvedValue(testOverview());
  vi.mocked(api.getRestorePoints)
    .mockReset()
    .mockResolvedValue({ ...empty, points: [] });
  vi.mocked(api.getBackupRuns)
    .mockReset()
    .mockResolvedValue({ ...empty, runs: [] });
  vi.mocked(api.startBackupRun).mockReset().mockResolvedValue(job());
  vi.mocked(api.startBackupVerify).mockReset().mockResolvedValue(job('job-2', 'Check'));
  vi.mocked(jobs.followJob)
    .mockReset()
    .mockResolvedValue({ status: 'completed' } as never);
  toastStore.toasts = [];
});
afterEach(() => maintenance.reset());

describe('BackupPage', () => {
  it('shows a skeleton, then a card per target under the title Backup', async () => {
    vi.mocked(api.getBackupOverview).mockResolvedValue(
      testOverview({
        targets: [
          testTarget(),
          testTarget({ target_id: 'second', name: 'Offsite', display_name: 'Offsite' }),
        ],
      }),
    );
    const el = mountUi(BackupPage);
    expect(el.querySelector('[role="status"][aria-label="Loading"]')).not.toBeNull();
    await settle();
    expect(document.querySelector('h1')!.textContent).toBe('Backup');
    expect(document.querySelectorAll('[data-testid="backup-target"]')).toHaveLength(2);
    expect(document.body.textContent).toContain('Offsite');
  });

  it('says how to add a target, in the served words, when there is none', async () => {
    vi.mocked(api.getBackupOverview).mockResolvedValue(testOverview({ targets: [] }));
    mountUi(BackupPage);
    await settle();
    const empty = document.querySelector('[data-testid="empty-state"]')!;
    expect(empty.textContent).toContain(testOverview().add_target_hint);
    expect(byId('add-target-command').tagName).toBe('CODE');
    expect(byId('add-target-command').textContent).toBe(
      testOverview().add_target_command,
    );
    expect(document.querySelector('[data-testid="backup-target"]')).toBeNull();
  });

  it('copies the command for adding a target and says it was copied', async () => {
    const write = vi.fn().mockResolvedValue(undefined);
    vi.stubGlobal('navigator', { clipboard: { writeText: write } });
    vi.mocked(api.getBackupOverview).mockResolvedValue(testOverview({ targets: [] }));
    mountUi(BackupPage);
    await settle();
    document.querySelector<HTMLButtonElement>('[data-testid="add-target-copy"]')!.click();
    await settle();
    expect(write).toHaveBeenCalledWith(testOverview().add_target_command);
    expect(toasts()).toContain('Command copied');
    vi.unstubAllGlobals();
  });

  it('shows a card-shaped skeleton while the page loads, not a column of bars', () => {
    vi.mocked(api.getBackupOverview).mockReturnValue(new Promise(() => {}));
    mountUi(BackupPage);
    const loading = byId('backup-loading');
    expect(
      loading.querySelector('[data-testid="backup-target-skeleton"]'),
    ).not.toBeNull();
    expect(loading.querySelectorAll('[data-testid="skeleton-restore-row"]')).toHaveLength(
      3,
    );
    expect(loading.getAttribute('aria-busy')).toBe('true');
  });

  it('shows the served sentence of a failed read alone, so the page does not say "try again" twice', async () => {
    vi.mocked(api.getBackupOverview).mockRejectedValue(
      new ApiError(500, '/x', {
        detail: 'The backup page could not be read. Try again in a moment.',
      }),
    );
    mountUi(BackupPage);
    await settle();
    const text = byId('error-state-message').textContent!;
    expect(text).toBe('The backup page could not be read. Try again in a moment.');
  });

  it('gives a sentence, never a bare status, when the server served none', async () => {
    vi.mocked(api.getBackupOverview).mockRejectedValue(new ApiError(502, '/x', {}));
    mountUi(BackupPage);
    await settle();
    const text = byId('error-state-message').textContent!;
    expect(text).not.toMatch(/answered 502/);
    expect(text).toBe(
      'The server answered with an error but gave no reason. Check that the server is running, then try again.',
    );
    expect(text.match(/try again/gi)).toHaveLength(1);
  });

  it('shows the served sentence of a failed read and reads again on Retry', async () => {
    vi.mocked(api.getBackupOverview)
      .mockRejectedValueOnce(
        new ApiError(500, '/x', { detail: 'The overview could not be read.' }),
      )
      .mockResolvedValueOnce(testOverview());
    mountUi(BackupPage);
    await settle();
    expect(document.body.textContent).toContain('The overview could not be read.');
    [...document.querySelectorAll('button')]
      .find((b) => b.textContent?.trim() === 'Retry')!
      .click();
    await settle();
    expect(document.querySelectorAll('[data-testid="backup-target"]')).toHaveLength(1);
  });

  it('shows the kept database only when the server serves one', async () => {
    mountUi(BackupPage);
    await settle();
    expect(document.querySelector('[data-testid="kept-database"]')).toBeNull();
  });

  it('shows the kept database with its served sentence', async () => {
    vi.mocked(api.getBackupOverview).mockResolvedValue(
      testOverview({ kept_database: testKeptDatabase() }),
    );
    mountUi(BackupPage);
    await settle();
    expect(byId('kept-database').textContent).toContain(testKeptDatabase().sentence);
  });

  it('takes the served maintenance state of the overview', async () => {
    vi.mocked(api.getBackupOverview).mockResolvedValue(
      testOverview({
        maintenance: {
          ...OPEN_SERVER,
          level: 'read_only',
          label: 'Restoring',
          message: 'Wait.',
        },
      }),
    );
    mountUi(BackupPage);
    await settle();
    expect(maintenance.readOnly).toBe(true);
  });

  it('backs up now: starts the job, follows it, says it finished and reads the overview again', async () => {
    mountUi(BackupPage);
    await settle();
    byId('target-run').click();
    await settle();
    expect(api.startBackupRun).toHaveBeenCalledWith(TARGET_ID);
    expect(jobs.followJob).toHaveBeenCalledWith(
      'job-1',
      expect.objectContaining({ read: expect.any(Function) }),
    );
    expect(toasts()).toContain('Backup started');
    expect(toasts()).toContain('Backup finished');
    expect(api.getBackupOverview).toHaveBeenCalledTimes(2);
    expect(api.getRestorePoints).toHaveBeenCalledTimes(2);
  });

  it('says why a job did not finish with the served sentence', async () => {
    vi.mocked(jobs.followJob).mockResolvedValue({
      status: 'failed',
      error_message: 'The backup disk is full.',
    } as never);
    mountUi(BackupPage);
    await settle();
    byId('target-run').click();
    await settle();
    expect(toasts()).toContain('The backup disk is full.');
    expect(toasts()).not.toContain('Backup finished');
  });

  it('shows the refusal of a start as served', async () => {
    vi.mocked(api.startBackupRun).mockRejectedValue(
      new ApiError(409, '/x', { detail: 'A backup is already running.' }),
    );
    mountUi(BackupPage);
    await settle();
    byId('target-run').click();
    await settle();
    expect(toasts()).toContain('A backup is already running.');
    expect(jobs.followJob).not.toHaveBeenCalled();
  });

  it('checks the newest copy now', async () => {
    mountUi(BackupPage);
    await settle();
    byId('target-check').click();
    await settle();
    expect(api.startBackupVerify).toHaveBeenCalledWith(TARGET_ID, null);
    expect(toasts()).toContain('Check finished');
  });

  it('checks the data of the repository now, without a restore', async () => {
    mountUi(BackupPage);
    await settle();
    byId('target-read').click();
    await settle();
    expect(api.startBackupVerify).toHaveBeenCalledWith(TARGET_ID, null, 'check');
    expect(toasts()).toContain('Check finished');
  });

  it('saves the changed settings and shows the target the server answered', async () => {
    vi.mocked(api.patchBackupTarget).mockResolvedValue(
      testTarget({ state_message: 'Saved. The next backup is at 04:00.' }),
    );
    mountUi(BackupPage);
    await settle();
    const input = byId('settings-keep-daily') as unknown as HTMLInputElement;
    input.value = '30';
    input.dispatchEvent(new Event('input', { bubbles: true }));
    flushSync();
    byId('settings-save').click();
    await settle();
    expect(api.patchBackupTarget).toHaveBeenCalledWith(TARGET_ID, { keep_daily: 30 });
    expect(byId('target-state').textContent).toContain(
      'Saved. The next backup is at 04:00.',
    );
  });

  it('hands an undone restore to the maintenance store', async () => {
    vi.mocked(api.getBackupOverview).mockResolvedValue(
      testOverview({ kept_database: testKeptDatabase() }),
    );
    vi.mocked(api.undoRestore).mockResolvedValue(job('job-undo', 'Undo'));
    const spy = vi.spyOn(maintenance, 'expectRestore');
    mountUi(BackupPage);
    await settle();
    byId('kept-undo').click();
    flushSync();
    byId('kept-confirm').click();
    await settle();
    expect(api.undoRestore).toHaveBeenCalledTimes(1);
    expect(spy).toHaveBeenCalledWith('job-undo');
  });

  it('frees the kept database, follows the job and reads the overview again', async () => {
    vi.mocked(api.getBackupOverview)
      .mockResolvedValueOnce(testOverview({ kept_database: testKeptDatabase() }))
      .mockResolvedValue(testOverview());
    vi.mocked(api.discardPreviousDatabase).mockResolvedValue(
      job('job-free', 'Free the space'),
    );
    mountUi(BackupPage);
    await settle();
    byId('kept-discard').click();
    flushSync();
    byId('kept-confirm').click();
    await settle();
    expect(api.discardPreviousDatabase).toHaveBeenCalledTimes(1);
    expect(jobs.followJob).toHaveBeenCalledWith('job-free', expect.anything());
    expect(document.querySelector('[data-testid="kept-database"]')).toBeNull();
  });
});
