import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { ApiError } from '$lib/api_errors';
import { mountUi } from '$lib/test/mountUi';
import { stubSentinels } from '$lib/test/sentinel';
import { TARGET_ID, testRun } from '$lib/test/fixtures/backup';
import * as api from '$lib/api_backup';
import TargetRuns from './TargetRuns.svelte';

const sentinels = stubSentinels();

vi.mock('$lib/api_backup', async (original) => ({
  ...(await original<typeof import('$lib/api_backup')>()),
  getBackupRuns: vi.fn(),
}));

const page = (n: number, from = 0, over: Record<string, unknown> = {}) => ({
  runs: Array.from({ length: n }, (_, i) =>
    testRun({ run_id: `run-${from + i}`, message: `Message ${from + i}` }),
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
const rows = () => document.querySelectorAll('[data-testid="backup-run"]');

beforeEach(() => vi.mocked(api.getBackupRuns).mockReset());

describe('TargetRuns', () => {
  it('marks each run with its served tone and a Checked chip only for a verified one', async () => {
    vi.mocked(api.getBackupRuns).mockResolvedValue({
      ...page(3),
      runs: [
        testRun({ run_id: 'a', status: 'partial', tone: 'warn', verified_at: null }),
        testRun({
          run_id: 'b',
          status: 'succeeded',
          tone: 'ok',
          verified_at: '2026-11-30T03:41:00Z',
        }),
        testRun({ run_id: 'c', status: 'failed', tone: 'bad', verified_at: null }),
      ],
    } as never);
    mountUi(TargetRuns, { targetId: TARGET_ID });
    await settle();
    const chip = (i: number, id: string) =>
      rows()[i]!.querySelector<HTMLElement>(`[data-testid="${id}"] .chip`);
    expect(chip(0, 'run-status')!.className).toContain('chip-warn');
    expect(chip(0, 'run-status')!.textContent).toContain('Partial');
    expect(chip(1, 'run-status')!.className).toContain('chip-success');
    expect(chip(2, 'run-status')!.className).toContain('chip-danger');
    expect(chip(0, 'run-checked')).toBeNull();
    expect(chip(2, 'run-checked')).toBeNull();
    const checked = chip(1, 'run-checked')!;
    expect(checked.textContent).toMatch(/Checked .*2026/);
    expect(checked.title).toMatch(/Checked .*2026/);
  });

  it('shows the served message of each run and of its check', async () => {
    vi.mocked(api.getBackupRuns).mockResolvedValue({
      ...page(2),
      runs: [
        testRun({
          message: 'Backed up 52,310 photos.',
          verify: {
            passed: true,
            error_code: null,
            message: 'Every count matched.',
            finished_at: '2026-11-30T03:41:00Z',
            read_subset: null,
            tables_checked: 84,
            originals_sampled: 0,
            originals_matched: 0,
          },
        }),
        testRun({ run_id: 'b', message: 'The disk is full.', verified_at: null }),
      ],
    } as never);
    mountUi(TargetRuns, { targetId: TARGET_ID });
    await settle();
    expect(rows()).toHaveLength(2);
    expect(rows()[0]!.textContent).toContain('Backed up 52,310 photos.');
    expect(rows()[0]!.textContent).toContain('Every count matched.');
    expect(rows()[1]!.textContent).toContain('The disk is full.');
    expect(api.getBackupRuns).toHaveBeenCalledWith(TARGET_ID, null, expect.anything());
  });

  it('says there is no run yet', async () => {
    vi.mocked(api.getBackupRuns).mockResolvedValue(page(0) as never);
    mountUi(TargetRuns, { targetId: TARGET_ID });
    await settle();
    expect(document.querySelector('[data-testid="empty-state"]')).not.toBeNull();
  });

  it('shows more by the served cursor', async () => {
    vi.mocked(api.getBackupRuns)
      .mockResolvedValueOnce(page(2, 0, { next_cursor: 'c2', total: 3 }) as never)
      .mockResolvedValueOnce(page(1, 2, { total: 3 }) as never);
    mountUi(TargetRuns, { targetId: TARGET_ID });
    await settle();
    expect(document.querySelector('button[data-testid="runs-more"]')).toBeNull();
    sentinels.enter();
    sentinels.enter();
    await settle();
    expect(api.getBackupRuns).toHaveBeenCalledTimes(2);
    expect(api.getBackupRuns).toHaveBeenLastCalledWith(
      TARGET_ID,
      'c2',
      expect.anything(),
    );
    expect(rows()).toHaveLength(3);
  });

  it('shows the served sentence of a failed read and tries again', async () => {
    vi.mocked(api.getBackupRuns)
      .mockRejectedValueOnce(
        new ApiError(500, '/x', { detail: 'The runs could not be read.' }),
      )
      .mockResolvedValueOnce(page(1) as never);
    mountUi(TargetRuns, { targetId: TARGET_ID });
    await settle();
    expect(document.body.textContent).toContain('The runs could not be read.');
    [...document.querySelectorAll('button')]
      .find((b) => b.textContent?.trim() === 'Retry')!
      .click();
    await settle();
    expect(rows()).toHaveLength(1);
  });
});
