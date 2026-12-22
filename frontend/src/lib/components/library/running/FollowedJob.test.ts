import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import FollowedJob from './FollowedJob.svelte';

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
const props = () => ({ jobId: 'job-1', label: 'Places', onended: vi.fn() });

beforeEach(() => {
  vi.clearAllMocks();
  vi.useFakeTimers();
});

afterEach(() => {
  vi.useRealTimers();
});

describe('FollowedJob', () => {
  it.each([
    [
      jobView('completed_with_errors', { error_message: '3 photos were skipped.' }),
      ['Places finished with errors', '3 photos were skipped.'],
    ],
    [
      jobView('paused', { pause_reason: 'Paused while training uses the GPU.' }),
      ['Places: Paused while training uses the GPU.'],
    ],
    [jobView('paused'), ['Places: Paused']],
    [jobView('cancelled'), ['Places: Canceled']],
    [jobView('interrupted'), ['Places: Interrupted']],
  ])('says how a job that reads $status stands', async (view, words) => {
    getJob.mockResolvedValue(view);
    const p = props();
    const el = mountUi(FollowedJob, p);
    await elapse(0);
    for (const word of words) expect(el.textContent).toContain(word);
    expect(p.onended).toHaveBeenCalledWith(view);
  });

  it('stops reading when the screen closes', async () => {
    getJob.mockResolvedValue(jobView('running'));
    const p = props();
    const target = document.body.appendChild(document.createElement('div'));
    const line = mount(FollowedJob, { target, props: p });
    await elapse(5_000);
    const before = getJob.mock.calls.length;
    expect(before).toBeGreaterThan(1);
    await unmount(line);
    target.remove();
    await elapse(60_000);
    expect(getJob).toHaveBeenCalledTimes(before);
    expect(p.onended).not.toHaveBeenCalled();
  });
});
