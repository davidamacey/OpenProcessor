import { beforeEach, describe, expect, it, vi } from 'vitest';
import { setScopedPrefix } from '$lib/api';
import { deferredJob, startedRef } from '$lib/test/jobFixture';
import { mountUi } from '$lib/test/mountUi';

const api = vi.hoisted(() => ({
  getExclusion: vi.fn(),
  getExclusionCoverage: vi.fn(),
  startExclusionSweep: vi.fn(),
  getJob: vi.fn(),
}));
vi.mock('$lib/api_libraryExclusions', async () => ({
  ...(await vi.importActual<object>('$lib/api_libraryExclusions')),
  getExclusion: api.getExclusion,
  getExclusionCoverage: api.getExclusionCoverage,
  startExclusionSweep: api.startExclusionSweep,
}));
vi.mock('$lib/api_jobs', () => ({ getJob: api.getJob }));
vi.mock('./CoveragePanel.svelte', () => ({ default: () => {} }));
import RuleScreen from './RuleScreen.svelte';

const q = (el: HTMLElement, id: string) =>
  el.querySelector<HTMLElement>(`[data-testid="${id}"]`);

beforeEach(() => {
  Object.values(api).forEach((f) => f.mockReset());
  setScopedPrefix('/curation/projects/holiday');
  api.getExclusion.mockResolvedValue({
    rule_id: 'r1',
    subject_kind: 'person',
    subject_label: 'Ana',
    level: 'hidden',
    enabled: true,
    note: null,
    updated_at: '2026-12-01T09:30:00Z',
    n_candidates: 0,
    cover_url: null,
    revision: 1,
  });
  api.getExclusionCoverage.mockResolvedValue({});
  api.startExclusionSweep.mockResolvedValue(startedRef('Search for the person'));
});

async function start() {
  const job = deferredJob();
  api.getJob.mockReturnValue(job.read);
  const el = mountUi(RuleScreen, { ruleId: 'r1' });
  await vi.waitFor(() => expect(q(el, 'rule-sweep')).not.toBeNull());
  const reads = api.getExclusionCoverage.mock.calls.length;
  q(el, 'rule-sweep')!.click();
  await vi.waitFor(() => expect(api.getJob).toHaveBeenCalled());
  return { el, job, reads };
}

describe('Search again', () => {
  it('reads the rule and its coverage again only once the sweep has ended', async () => {
    const { el, job, reads } = await start();
    await vi.waitFor(() => expect(q(el, 'followed-job')).not.toBeNull());
    expect(api.getExclusionCoverage).toHaveBeenCalledTimes(reads);
    job.end('completed');
    await vi.waitFor(() =>
      expect(api.getExclusionCoverage).toHaveBeenCalledTimes(reads + 1),
    );
    expect(api.getExclusion).toHaveBeenCalledTimes(2);
  });

  it('says why a failed sweep failed', async () => {
    const { el, job } = await start();
    job.end('failed', 'No face of this person is stored.');
    await vi.waitFor(() =>
      expect(q(el, 'followed-job')?.textContent).toContain(
        'No face of this person is stored.',
      ),
    );
  });
});
