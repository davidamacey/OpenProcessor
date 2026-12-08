import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import {
  TARGET_ID,
  testRestorePoint,
  testRun,
  testTarget,
} from '$lib/test/fixtures/backup';
import { maintenance } from '$stores/maintenance.svelte';
import * as api from '$lib/api_backup';
import TargetCard from './TargetCard.svelte';

vi.mock('$lib/api_backup', async (original) => ({
  ...(await original<typeof import('$lib/api_backup')>()),
  getBackupRuns: vi.fn(),
  getRestorePoints: vi.fn(),
}));

const empty = { next_cursor: null, total: 0, total_capped: false, total_unknown: false };
const byId = (id: string) =>
  document.querySelector<HTMLButtonElement>(`[data-testid="${id}"]`)!;
const open = (over: Record<string, unknown> = {}) => {
  const props = {
    target: testTarget(),
    timeZones: ['UTC', 'Europe/Lisbon'],
    busy: null,
    version: 0,
    onrun: vi.fn(),
    oncheck: vi.fn(),
    onread: vi.fn(),
    onsave: vi.fn().mockResolvedValue(undefined),
    ...over,
  };
  mountUi(TargetCard, props);
  flushSync();
  return props;
};

beforeEach(() => {
  vi.mocked(api.getRestorePoints)
    .mockReset()
    .mockResolvedValue({ ...empty, points: [] });
  vi.mocked(api.getBackupRuns)
    .mockReset()
    .mockResolvedValue({ ...empty, runs: [] });
});
afterEach(() => maintenance.reset());

describe('TargetCard', () => {
  it('shows the served state sentence and carries the served state as an attribute', () => {
    open({
      target: testTarget({
        state: 'served-state',
        state_message: 'Backed up 9 minutes ago.',
      }),
    });
    const card = byId('backup-target');
    expect(card.textContent).toContain('Backed up 9 minutes ago.');
    expect(card.getAttribute('data-state')).toBe('served-state');
  });

  it('draws the state by its served tone: a distinct icon and tint, never by the state name', () => {
    const seen = new Map<string, string>();
    for (const tone of ['ok', 'warn', 'bad', 'neutral'] as const) {
      document.body.replaceChildren();
      open({ target: testTarget({ state: 'unknown-state', tone }) });
      const line = byId('target-state');
      expect(line.getAttribute('data-tone')).toBe(tone);
      const icon = line.querySelector('svg')!.getAttribute('class')!;
      seen.set(
        tone,
        icon.split(' ').find((c) => c.startsWith('lucide-'))!,
      );
    }
    expect(new Set(seen.values()).size).toBe(4);
    document.body.replaceChildren();
    open({ target: testTarget({ tone: 'bad' }) });
    expect(byId('target-state').className).toContain('bg-danger-soft');
    document.body.replaceChildren();
    open({ target: testTarget({ tone: 'ok' }) });
    expect(byId('target-state').className).toContain('bg-success-soft');
    document.body.replaceChildren();
    open({ target: testTarget({ tone: 'warn' }) });
    expect(byId('target-state').className).toContain('bg-warn-soft');
  });

  it('shows the served warnings first, as warnings, and not again in the not-copied list', () => {
    const sentence = 'Your uploaded photos are not copied by this place.';
    open({
      target: testTarget({
        warnings: [sentence],
        not_included: ['Thumbnails are made again when you look at a photo.'],
      }),
    });
    const warning = byId('target-warnings');
    expect(warning.textContent).toContain(sentence);
    expect(warning.className).toContain('bg-warn-soft');
    expect(warning.querySelector('svg')).not.toBeNull();
    expect(byId('target-not-included').textContent).not.toContain(sentence);
    const card = byId('backup-target');
    expect(
      card
        .querySelector('[data-testid="target-state"]')!
        .compareDocumentPosition(warning) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
  });

  it('shows no warning block when the server serves none', () => {
    open();
    expect(document.querySelector('[data-testid="target-warnings"]')).toBeNull();
  });

  it('shows the last good backup, the last backup, the next one and the size', () => {
    open();
    const text = byId('backup-target').textContent!;
    expect(byId('target-last-good').textContent).toContain('2026');
    expect(byId('target-last-run').textContent).toContain('2026');
    expect(byId('target-next').textContent).toContain('2026');
    expect(text).toContain('48.0 GB');
    expect(text).toContain('Every 24 hours');
    expect(text).toContain('14 daily, 8 weekly, 12 monthly');
  });

  it('says where the copies are kept in words, with the repository only in a tooltip', () => {
    open({ target: testTarget() });
    const place = byId('backup-target').querySelector('p[title]')!;
    expect(place.textContent!.trim()).toBe('A folder on this server');
    expect(place.getAttribute('title')).toBe('/backup/local/repository');
    expect(byId('backup-target').querySelector('code')).toBeNull();
  });

  it('says plainly when nothing has run, been checked or been scheduled', () => {
    open({
      target: testTarget({
        enabled: false,
        last_run: null,
        last_success_at: null,
        last_verified_at: null,
        next_due_at: null,
        bytes_total: null,
      }),
    });
    expect(byId('target-last-good').textContent).toContain('Not tested yet');
    expect(byId('target-last-run').textContent).toContain('No backup yet');
    expect(byId('target-next').textContent).toContain('Not scheduled');
    expect(byId('backup-target').textContent).toContain('Scheduled backups are off');
  });

  it('lists what is copied, the folders named, and what is left out in the served words', () => {
    open({
      target: testTarget({
        includes: {
          originals: true,
          state_files: false,
          promoted_models: true,
          install_files: false,
          sources: ['holiday-folder'],
        },
        not_included: ['Thumbnails are made again when you look at a photo.'],
        bucket_versioning_message: 'The bucket keeps old versions of files.',
      }),
    });
    const text = byId('backup-target').textContent!;
    expect(text).toContain('Photos you uploaded');
    expect(text).toContain('Promoted models');
    expect(text).not.toContain('Training runs and imported files, ');
    expect(text).toContain('holiday-folder');
    expect(text).toContain('Thumbnails are made again when you look at a photo.');
    expect(text).toContain('The bucket keeps old versions of files.');
  });

  it('starts a backup, a restore test and a data check from their buttons', () => {
    const props = open();
    byId('target-run').click();
    byId('target-check').click();
    byId('target-read').click();
    expect(props.onrun).toHaveBeenCalledWith(TARGET_ID);
    expect(props.oncheck).toHaveBeenCalledWith(TARGET_ID);
    expect(props.onread).toHaveBeenCalledWith(TARGET_ID);
  });

  it('says in a tooltip what each check does', () => {
    open();
    expect(byId('target-check').title).toContain('Restores');
    expect(byId('target-read').title).toBe(
      'Each check reads the next share of the backup data to find damage, so all of it is read over several checks. Restores nothing.',
    );
  });

  it('shows the running act busy and the other off with a reason', () => {
    open({ busy: 'run' });
    expect(byId('target-run').getAttribute('aria-busy')).toBe('true');
    expect(byId('target-check').getAttribute('aria-disabled')).toBe('true');
    expect(byId('target-check').title).not.toBe('');
    expect(byId('target-read').getAttribute('aria-disabled')).toBe('true');
  });

  it('shows the data check busy and the others off while it runs', () => {
    open({ busy: 'read' });
    expect(byId('target-read').getAttribute('aria-busy')).toBe('true');
    expect(byId('target-run').getAttribute('aria-disabled')).toBe('true');
    expect(byId('target-check').getAttribute('aria-disabled')).toBe('true');
  });

  it('turns both acts off, with the served reason, while the server is in maintenance', () => {
    maintenance.accept({
      level: 'read_only',
      reason: 'restore',
      run_id: null,
      step: 1,
      steps_total: 11,
      label: 'Restoring',
      message: 'Nothing can be changed until the restore is done.',
      since: null,
    });
    open();
    for (const id of ['target-run', 'target-check', 'target-read']) {
      expect(byId(id).getAttribute('aria-disabled')).toBe('true');
      expect(byId(id).title).toBe('Nothing can be changed until the restore is done.');
    }
  });

  it('turns the checks off, with the served reason, where the copies cannot be used, and leaves Back up now on', () => {
    const reason =
      'Nothing has been backed up here yet, so there is nothing to check or restore.';
    open({ target: testTarget({ copies_unavailable: reason }) });
    for (const id of ['target-check', 'target-read']) {
      expect(byId(id).getAttribute('aria-disabled')).toBe('true');
      expect(byId(id).title).toBe(reason);
    }
    expect(byId('target-run').getAttribute('aria-disabled')).toBeNull();
    expect(byId('target-run').disabled).toBe(false);
  });

  it('hands the served reason to the restore points', async () => {
    const reason = 'This backup place was not found, so its copies cannot be restored.';
    vi.mocked(api.getRestorePoints).mockResolvedValue({
      ...empty,
      points: [testRestorePoint()],
    });
    open({ target: testTarget({ copies_unavailable: reason }) });
    await new Promise((r) => setTimeout(r, 0));
    flushSync();
    expect(byId('restore-open').getAttribute('aria-disabled')).toBe('true');
    expect(byId('restore-open').title).toBe(reason);
  });

  it('makes the served main act the one filled button', () => {
    open({ target: testTarget({ primary_act: 'run' }) });
    expect(byId('target-run').className).toContain('btn-primary');
    expect(byId('target-check').className).not.toContain('btn-primary');
    document.body.replaceChildren();
    open({ target: testTarget({ primary_act: 'check' }) });
    expect(byId('target-check').className).toContain('btn-primary');
    expect(byId('target-run').className).not.toContain('btn-primary');
    const acts = ['target-run', 'target-check', 'target-read'].map((id) => byId(id));
    expect(acts.filter((b) => b.className.includes('btn-primary'))).toHaveLength(1);
  });

  it('makes the recent backups the filled button when the server asks for them, and keeps Back up now enabled', () => {
    open({
      target: testTarget({
        primary_act: 'runs',
        see_runs_label: 'See the recent backups',
      }),
    });
    expect(byId('target-see-runs').className).toContain('btn-primary');
    expect(byId('target-run').className).not.toContain('btn-primary');
    expect(byId('target-run').hasAttribute('disabled')).toBe(false);
    const acts = ['target-run', 'target-check', 'target-read', 'target-see-runs'].map(
      (id) => byId(id),
    );
    expect(acts.filter((b) => b.className.includes('btn-primary'))).toHaveLength(1);
  });

  it('offers the runs beside a state that went wrong, by the served label, and opens them', async () => {
    open({ target: testTarget({ see_runs_label: 'See the recent backups' }) });
    const link = byId('target-see-runs');
    expect(link.textContent!.trim()).toBe('See the recent backups');
    expect(api.getBackupRuns).not.toHaveBeenCalled();
    link.click();
    flushSync();
    await new Promise((r) => setTimeout(r, 0));
    expect(api.getBackupRuns).toHaveBeenCalledTimes(1);
    expect((byId('target-runs-disclosure') as unknown as HTMLDetailsElement).open).toBe(
      true,
    );
  });

  it('shows no runs button when the server serves no label', () => {
    open();
    expect(document.querySelector('[data-testid="target-see-runs"]')).toBeNull();
  });

  it('reads the restore points at once and the runs only when asked', async () => {
    open({ target: testTarget({ last_run: testRun() }) });
    await new Promise((r) => setTimeout(r, 0));
    expect(api.getRestorePoints).toHaveBeenCalledTimes(1);
    expect(api.getBackupRuns).not.toHaveBeenCalled();
    byId('target-runs-disclosure').querySelector('summary')!.click();
    flushSync();
    await new Promise((r) => setTimeout(r, 0));
    expect(api.getBackupRuns).toHaveBeenCalledTimes(1);
  });

  it('has the editors behind its own heading', () => {
    open();
    expect(
      byId('backup-target').querySelector('[data-testid="target-settings"]'),
    ).not.toBeNull();
  });
});
