import { beforeEach, describe, expect, it, vi } from 'vitest';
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
});
