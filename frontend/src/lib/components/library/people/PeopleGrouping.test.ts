import { beforeEach, describe, expect, it, vi } from 'vitest';
import { setScopedPrefix } from '$lib/api';
import { deferredJob, startedRef } from '$lib/test/jobFixture';
import { mountUi } from '$lib/test/mountUi';

const api = vi.hoisted(() => ({
  getPeople: vi.fn(),
  getGroupingStatus: vi.fn(),
  getReviewCounts: vi.fn(),
  startGrouping: vi.fn(),
  getJob: vi.fn(),
}));
vi.mock('$lib/api_libraryPeople', async () => ({
  ...(await vi.importActual<object>('$lib/api_libraryPeople')),
  getPeople: api.getPeople,
  getGroupingStatus: api.getGroupingStatus,
  getReviewCounts: api.getReviewCounts,
  startGrouping: api.startGrouping,
}));
vi.mock('$lib/api_jobs', () => ({ getJob: api.getJob }));
import PeopleScreen from './PeopleScreen.svelte';

const q = (el: HTMLElement, id: string) =>
  el.querySelector<HTMLElement>(`[data-testid="${id}"]`);
const groupButton = (el: HTMLElement) =>
  [...el.querySelectorAll('button')].find((b) =>
    b.textContent!.includes('Group new faces'),
  )!;

beforeEach(() => {
  Object.values(api).forEach((f) => f.mockReset());
  setScopedPrefix('/curation/projects/holiday');
  api.getPeople.mockResolvedValue({
    people: [],
    next_cursor: null,
    total: 0,
    total_capped: false,
    total_unknown: false,
  });
  api.getReviewCounts.mockReturnValue(new Promise(() => {}));
  api.getGroupingStatus.mockResolvedValue({
    last_run_at: null,
    faces_unassigned: 0,
    faces_unassigned_capped: false,
    faces_unassigned_unknown: false,
  });
  api.startGrouping.mockResolvedValue(startedRef('Group faces'));
});

async function start() {
  const job = deferredJob();
  api.getJob.mockReturnValue(job.read);
  const el = mountUi(PeopleScreen, {});
  await vi.waitFor(() => expect(q(el, 'empty-state')).not.toBeNull());
  const reads = api.getPeople.mock.calls.length;
  groupButton(el).click();
  await vi.waitFor(() => expect(api.getJob).toHaveBeenCalled());
  return { el, job, reads };
}

describe('Group new faces', () => {
  it('shows the job state and reads the people again only once it has ended', async () => {
    const { el, job, reads } = await start();
    await vi.waitFor(() => expect(q(el, 'followed-job')?.textContent).toBeTruthy());
    expect(api.getPeople).toHaveBeenCalledTimes(reads);
    job.end('completed');
    await vi.waitFor(() => expect(api.getPeople).toHaveBeenCalledTimes(reads + 1));
    await vi.waitFor(() =>
      expect(q(el, 'followed-job')?.textContent?.trim()).toBe('Group faces finished'),
    );
  });

  it('says why a failed run failed', async () => {
    const { el, job } = await start();
    job.end('failed', 'The model is not loaded.');
    await vi.waitFor(() =>
      expect(q(el, 'followed-job')?.textContent).toContain('The model is not loaded.'),
    );
  });
});
