import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { setScopedPrefix } from '$lib/api';
import { mountUi } from '$lib/test/mountUi';
import { toastStore } from '$stores/toast.svelte';
import HealthReport from './HealthReport.svelte';

const getHealthReport = vi.fn();
const runHealthCheck = vi.fn();
const setFindingDismissed = vi.fn();
vi.mock('$lib/api_libraryRunning', () => ({
  getHealthReport: (...a: unknown[]) => getHealthReport(...a),
  runHealthCheck: (...a: unknown[]) => runHealthCheck(...a),
  setFindingDismissed: (...a: unknown[]) => setFindingDismissed(...a),
}));

const getJob = vi.fn();
vi.mock('$lib/api_jobs', () => ({ getJob: (...a: unknown[]) => getJob(...a) }));

const jobView = (status: string, over: Record<string, unknown> = {}) => ({
  id: 'job-1',
  status,
  progress: {},
  error_message: null,
  pause_reason: null,
  ...over,
});
const elapse = async (ms: number) => {
  await vi.advanceTimersByTimeAsync(ms);
  flushSync();
};
const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const TITLES: Record<string, string> = {
  missing_original: 'Originals that are missing',
  unknown_file: 'Files that are not in your library',
};
const finding = (id: string, kind: string, sentence: string, state = 'open') => ({
  finding_id: id,
  kind,
  kind_label: TITLES[kind] ?? 'Served title',
  state,
  sentence,
  image_id: null,
  path: `Trips/${id}.JPG`,
  found_at: '2026-11-27T02:10:00Z',
  closed_at: null,
});
const report = (findings: unknown[], over: Record<string, unknown> = {}) => ({
  next_cursor: null,
  total: findings.length,
  total_capped: false,
  total_unknown: false,
  findings,
  last_run_at: '2026-11-27T02:00:00Z',
  stopped_at_limit: false,
  checked_share_30d: 0.62,
  sentence: 'Last night 2 problems were found.',
  ...over,
});

beforeEach(() => {
  vi.clearAllMocks();
  toastStore.toasts = [];
  setScopedPrefix('/curation/projects/p');
});

afterEach(() => {
  vi.useRealTimers();
});

describe('HealthReport', () => {
  it('says the served sentence once when nothing needs attention', async () => {
    getHealthReport.mockResolvedValue(
      report([], { sentence: 'Nothing needs attention.' }),
    );
    const el = mountUi(HealthReport);
    await settle();
    expect(el.textContent!.match(/Nothing needs attention/g)!.length).toBe(2);
  });

  it('shows the served sentences, grouped by kind', async () => {
    getHealthReport.mockResolvedValue(
      report([
        finding('a', 'missing_original', 'The original of A.JPG is gone.'),
        finding('b', 'missing_original', 'The original of B.JPG is gone.'),
        finding('c', 'unknown_file', 'C.JPG is not in your library.'),
      ]),
    );
    const el = mountUi(HealthReport);
    await settle();
    expect(el.textContent).toContain('Last night 2 problems were found.');
    expect(el.textContent).toContain('The original of A.JPG is gone.');
    expect(el.querySelectorAll('[data-testid="finding-group"]').length).toBe(2);
    expect(el.querySelectorAll('[data-testid="finding"]').length).toBe(3);
    expect(el.textContent).toContain('Originals that are missing');
    expect(el.textContent).toContain('Files that are not in your library');
  });

  it('titles a section with the title the backend served, for any kind', async () => {
    getHealthReport.mockResolvedValue(
      report([finding('a', 'a_kind_added_later', 'Something is off.')]),
    );
    const el = mountUi(HealthReport);
    await settle();
    expect(el.textContent).toContain('Served title');
  });

  it('dismisses a finding and offers Undo, which shows it again', async () => {
    getHealthReport.mockResolvedValue(
      report([finding('a', 'unknown_file', 'A is unknown.')]),
    );
    setFindingDismissed.mockResolvedValue(report([]));
    const el = mountUi(HealthReport);
    await settle();
    el.querySelector<HTMLButtonElement>('[data-testid="finding-dismiss"]')!.click();
    await settle();
    expect(setFindingDismissed).toHaveBeenCalledWith('a', true);
    const undo = toastStore.toasts.find((t) => t.action?.label === 'Undo')!;
    undo.action!.run();
    await settle();
    expect(setFindingDismissed).toHaveBeenLastCalledWith('a', false);
  });

  it('cannot start the check twice while it is starting', async () => {
    getHealthReport.mockResolvedValue(report([]));
    let release: (v: unknown) => void = () => {};
    runHealthCheck.mockReturnValue(new Promise((r) => (release = r)));
    const el = mountUi(HealthReport);
    await settle();
    const btn = el.querySelector<HTMLButtonElement>('[data-testid="health-run"]')!;
    btn.click();
    btn.click();
    flushSync();
    expect(runHealthCheck).toHaveBeenCalledTimes(1);
    release({
      id: 'j',
      label: 'Health check',
      kind: 'k',
      kind_label: 'k',
      started_at: null,
    });
    await settle();
  });

  it('asks for the closed findings behind "Show all"', async () => {
    getHealthReport.mockResolvedValue(report([]));
    const el = mountUi(HealthReport);
    await settle();
    el.querySelector<HTMLInputElement>('[data-testid="health-show-all"]')!.click();
    await settle();
    expect(getHealthReport).toHaveBeenLastCalledWith(
      { closed: true, cursor: null },
      expect.anything(),
    );
  });

  it('says when the last run stopped at its limit', async () => {
    getHealthReport.mockResolvedValue(report([], { stopped_at_limit: true }));
    const el = mountUi(HealthReport);
    await settle();
    expect(el.querySelector('[data-testid="health-stopped"]')).not.toBeNull();
  });

  it('shows the served failure with a retry', async () => {
    getHealthReport.mockRejectedValue(new Error('The report could not be read.'));
    const el = mountUi(HealthReport);
    await settle();
    expect(el.textContent).toContain('The report could not be read.');
  });

  it('never says nothing needs attention before the first run', async () => {
    getHealthReport.mockResolvedValue(
      report([], { last_run_at: null, sentence: 'The check has not run yet.' }),
    );
    const el = mountUi(HealthReport);
    await settle();
    expect(el.textContent).not.toContain('Nothing needs attention');
    expect(el.querySelector('[data-testid="empty-state"]')!.textContent).toContain(
      'Not checked yet',
    );
  });

  const run = async (el: HTMLElement) => {
    el.querySelector<HTMLButtonElement>('[data-testid="health-run"]')!.click();
    await elapse(0);
  };

  it('follows the check it started and reads the report again when it ends', async () => {
    vi.useFakeTimers();
    getHealthReport
      .mockResolvedValueOnce(report([], { last_run_at: null }))
      .mockResolvedValue(report([finding('a', 'unknown_file', 'A is unknown.')]));
    runHealthCheck.mockResolvedValue({ id: 'job-1', label: 'Health check' });
    getJob
      .mockResolvedValueOnce(jobView('queued', { queue_ahead: 2 }))
      .mockResolvedValue(jobView('completed'));
    const el = mountUi(HealthReport);
    await elapse(0);
    await run(el);
    const line = () => el.querySelector('[data-testid="followed-job"]')!.textContent;
    expect(line()).toContain('Queued, 2 ahead');
    expect(getHealthReport).toHaveBeenCalledTimes(1);
    expect(
      el.querySelector<HTMLButtonElement>('[data-testid="health-run"]')!.disabled,
    ).toBe(true);
    await elapse(5_000);
    expect(line()).toContain('Health check finished');
    expect(getHealthReport).toHaveBeenCalledTimes(2);
    expect(el.textContent).toContain('A is unknown.');
    expect(
      el.querySelector<HTMLButtonElement>('[data-testid="health-run"]')!.disabled,
    ).toBe(false);
  });

  it('shows the message of a check that failed', async () => {
    vi.useFakeTimers();
    getHealthReport.mockResolvedValue(report([]));
    runHealthCheck.mockResolvedValue({ id: 'job-1', label: 'Health check' });
    getJob.mockResolvedValue(
      jobView('failed', { error_message: 'The folder is not connected.' }),
    );
    const el = mountUi(HealthReport);
    await elapse(0);
    await run(el);
    const alert = el.querySelector('[data-testid="followed-job"] [role="alert"]')!;
    expect(alert.textContent).toContain('The folder is not connected.');
  });

  it('says when the state of the check cannot be read, and reads it again on request', async () => {
    vi.useFakeTimers();
    getHealthReport.mockResolvedValue(report([]));
    runHealthCheck.mockResolvedValue({ id: 'job-1', label: 'Health check' });
    getJob.mockRejectedValue(new Error('No route.'));
    const el = mountUi(HealthReport);
    await elapse(0);
    await run(el);
    await elapse(10_000);
    const alert = el.querySelector('[data-testid="followed-job"] [role="alert"]')!;
    expect(alert.textContent).toContain('No route.');
    getJob.mockResolvedValue(jobView('completed'));
    el.querySelector<HTMLButtonElement>('[data-testid="followed-job-retry"]')!.click();
    await elapse(0);
    expect(el.querySelector('[data-testid="followed-job"]')!.textContent).toContain(
      'Health check finished',
    );
  });
});
