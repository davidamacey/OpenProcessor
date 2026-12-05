import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { ApiError } from '$lib/api_errors';
import { formatInstant } from '$lib/format/date';
import { mountUi } from '$lib/test/mountUi';
import { stubSentinels } from '$lib/test/sentinel';
import { TARGET_ID, testRestorePoint } from '$lib/test/fixtures/backup';
import { maintenance } from '$stores/maintenance.svelte';
import * as api from '$lib/api_backup';
import RestorePoints from './RestorePoints.svelte';

const sentinels = stubSentinels();

vi.mock('$lib/api_backup', async (original) => ({
  ...(await original<typeof import('$lib/api_backup')>()),
  getRestorePoints: vi.fn(),
}));

const page = (n: number, from = 0, over: Record<string, unknown> = {}) => ({
  points: Array.from({ length: n }, (_, i) =>
    testRestorePoint({
      run_id: `run-${from + i}`,
      label: `Copy ${from + i}`,
      confirm_phrase: `phrase ${from + i}`,
      summary: `Summary ${from + i}`,
    }),
  ),
  next_cursor: null,
  total: n,
  total_capped: false,
  total_unknown: false,
  ...over,
});
const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const rows = () => document.querySelectorAll('[data-testid="restore-point"]');

beforeEach(() => vi.mocked(api.getRestorePoints).mockReset());
afterEach(() => maintenance.reset());

describe('RestorePoints', () => {
  it('shows a skeleton, then the served words of each point', async () => {
    vi.mocked(api.getRestorePoints).mockResolvedValue(
      page(2, 0, {
        points: [
          testRestorePoint({ label: 'Copy 0', summary: 'Summary 0' }),
          testRestorePoint({
            run_id: 'b',
            label: 'Copy 1',
            verified: false,
            verified_at: null,
          }),
        ],
      }) as never,
    );
    const el = mountUi(RestorePoints, { targetId: TARGET_ID });
    expect(el.querySelector('[role="status"][aria-label="Loading"]')).not.toBeNull();
    await settle();
    expect(rows()).toHaveLength(2);
    expect(rows()[0]!.textContent).toContain('2026');
    expect(rows()[0]!.textContent).toContain('Summary 0');
    expect(rows()[0]!.textContent).toContain('48.0 GB');
    expect(rows()[0]!.textContent).toContain('Restore tested');
    expect(rows()[1]!.textContent).toContain('Not tested yet');
    expect(api.getRestorePoints).toHaveBeenCalledWith(TARGET_ID, null, expect.anything());
  });

  it('titles a point with its served date and puts the date of the check in the chip tooltip', async () => {
    vi.mocked(api.getRestorePoints).mockResolvedValue(
      page(2, 0, {
        points: [
          testRestorePoint(),
          testRestorePoint({ run_id: 'b', verified: false, verified_at: null }),
        ],
      }) as never,
    );
    mountUi(RestorePoints, { targetId: TARGET_ID });
    await settle();
    expect(rows()[0]!.querySelector('p')!.textContent!.trim()).toBe(
      formatInstant(testRestorePoint().taken_at),
    );
    const chipOf = (i: number) =>
      rows()[i]!.querySelector<HTMLElement>('[data-testid="point-checked"] .chip')!;
    expect(chipOf(0).className).toContain('chip-success');
    expect(chipOf(0).textContent!.trim()).toBe('Restore tested');
    expect(chipOf(0).title).toMatch(/^Restore test passed .*2026/);
    expect(chipOf(1).textContent!.trim()).toBe('Not tested yet');
    expect(chipOf(1).className).not.toContain('chip-success');
  });

  it('says there is nothing to restore yet', async () => {
    vi.mocked(api.getRestorePoints).mockResolvedValue(page(0) as never);
    mountUi(RestorePoints, { targetId: TARGET_ID });
    await settle();
    expect(document.querySelector('[data-testid="empty-state"]')).not.toBeNull();
    expect(rows()).toHaveLength(0);
  });

  it('shows more by the served cursor and counts them', async () => {
    vi.mocked(api.getRestorePoints)
      .mockResolvedValueOnce(page(2, 0, { next_cursor: 'c2', total: 3 }) as never)
      .mockResolvedValueOnce(page(1, 2, { total: 3 }) as never);
    mountUi(RestorePoints, { targetId: TARGET_ID });
    await settle();
    expect(document.body.textContent).toContain('2 of 3');
    expect(
      document.querySelector('button[data-testid="restore-points-more"]'),
    ).toBeNull();
    sentinels.enter();
    sentinels.enter();
    await settle();
    expect(api.getRestorePoints).toHaveBeenCalledTimes(2);
    expect(api.getRestorePoints).toHaveBeenLastCalledWith(
      TARGET_ID,
      'c2',
      expect.anything(),
    );
    expect(rows()).toHaveLength(3);
    expect(document.querySelector('[data-testid="restore-points-more"]')).toBeNull();
  });

  it('shows the failed read with its served sentence and tries again', async () => {
    vi.mocked(api.getRestorePoints)
      .mockRejectedValueOnce(
        new ApiError(500, '/x', { detail: 'The copies could not be read.' }),
      )
      .mockResolvedValueOnce(page(1) as never);
    mountUi(RestorePoints, { targetId: TARGET_ID });
    await settle();
    expect(document.body.textContent).toContain('The copies could not be read.');
    [...document.querySelectorAll('button')]
      .find((b) => b.textContent?.trim() === 'Retry')!
      .click();
    await settle();
    expect(rows()).toHaveLength(1);
  });

  it('opens the restore dialog for the chosen point', async () => {
    vi.mocked(api.getRestorePoints).mockResolvedValue(page(2) as never);
    mountUi(RestorePoints, { targetId: TARGET_ID });
    await settle();
    rows()[1]!.querySelector<HTMLButtonElement>('[data-testid="restore-open"]')!.click();
    flushSync();
    const dialog = document.querySelector('[data-testid="restore-dialog"]')!;
    expect(dialog.textContent).toContain('Copy 1');
    expect(dialog.textContent).toContain('phrase 1');
  });

  it('turns the restore buttons off, with the served reason, while the server is in maintenance', async () => {
    vi.mocked(api.getRestorePoints).mockResolvedValue(page(1) as never);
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
    mountUi(RestorePoints, { targetId: TARGET_ID });
    await settle();
    const open = document.querySelector<HTMLButtonElement>(
      '[data-testid="restore-open"]',
    )!;
    expect(open.getAttribute('aria-disabled')).toBe('true');
    expect(open.title).toBe('Nothing can be changed until the restore is done.');
    open.click();
    flushSync();
    expect(document.querySelector('[data-testid="restore-dialog"]')).toBeNull();
  });
});
