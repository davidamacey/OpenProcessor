import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import { testOverview } from '$lib/test/fixtures/backup';
import * as api from '$lib/api_backup';
import BackupAccess from './BackupAccess.svelte';

vi.mock('$lib/api_backup', async (original) => ({
  ...(await original<typeof import('$lib/api_backup')>()),
  getBackupOverview: vi.fn(),
}));

beforeEach(() => {
  vi.mocked(api.getBackupOverview).mockReset().mockResolvedValue(testOverview());
});
afterEach(() => {
  document.body.innerHTML = '';
});

describe('BackupAccess', () => {
  it('tells a member that only an administrator can manage backups, without calling the backup routes', async () => {
    mountUi(BackupAccess, { admin: false });
    await new Promise((r) => setTimeout(r, 0));
    flushSync();
    const text = document.body.textContent ?? '';
    expect(text).toContain('Only an administrator can manage backups');
    expect(document.querySelector('[data-testid="error-state"]')).toBeNull();
    expect(api.getBackupOverview).not.toHaveBeenCalled();
  });

  it('shows the backup page to an administrator', async () => {
    mountUi(BackupAccess, { admin: true });
    await vi.waitFor(() => {
      flushSync();
      expect(document.querySelector('[data-testid="backup-page"]')).not.toBeNull();
    });
    expect(api.getBackupOverview).toHaveBeenCalledOnce();
    expect(document.body.textContent).not.toContain('Only an administrator');
  });
});
