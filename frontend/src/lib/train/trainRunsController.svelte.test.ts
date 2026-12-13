/**
 * /train's status poll is disposed with the component: once the owning
 * effect root is torn down (the page unmounts) no interval keeps firing
 * status/run reads, and the in-flight status read is aborted.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';

vi.mock('$lib/api_train', async () => {
  const actual = await vi.importActual<typeof import('$lib/api_train')>('$lib/api_train');
  return { ...actual, getTrainStatus: vi.fn(), getTrainRuns: vi.fn() };
});
import { getTrainRuns, getTrainStatus } from '$lib/api_train';
import { createTrainRunsController } from './trainRunsController.svelte';

let cleanup: (() => void) | undefined;

beforeEach(() => {
  vi.useFakeTimers();
  vi.mocked(getTrainStatus).mockResolvedValue(null as never);
  vi.mocked(getTrainRuns).mockResolvedValue({
    items: [],
    total: 0,
    next_cursor: null,
  } as never);
});

afterEach(() => {
  cleanup?.();
  cleanup = undefined;
  vi.useRealTimers();
  vi.mocked(getTrainStatus).mockReset();
  vi.mocked(getTrainRuns).mockReset();
});

describe('train runs controller polling lifecycle', () => {
  it('polls while mounted and stops polling and aborts the read on teardown', async () => {
    cleanup = $effect.root(() => {
      createTrainRunsController();
    });
    flushSync();
    await vi.advanceTimersByTimeAsync(0);
    expect(getTrainStatus).toHaveBeenCalledTimes(1);

    await vi.advanceTimersByTimeAsync(10_000);
    expect(getTrainStatus).toHaveBeenCalledTimes(2);
    const signal = vi.mocked(getTrainStatus).mock.calls[1]?.[1] as AbortSignal;
    expect(signal.aborted).toBe(false);

    cleanup();
    cleanup = undefined;
    expect(signal.aborted).toBe(true);
    const statusCalls = vi.mocked(getTrainStatus).mock.calls.length;
    const runsCalls = vi.mocked(getTrainRuns).mock.calls.length;
    await vi.advanceTimersByTimeAsync(60_000);
    expect(getTrainStatus).toHaveBeenCalledTimes(statusCalls);
    expect(getTrainRuns).toHaveBeenCalledTimes(runsCalls);
  });
});

describe('train runs paging', () => {
  it('reads the next page by the served cursor and stops when there is none', async () => {
    const run = (id: string) => ({ job_id: id, state: 'finished' }) as never;
    vi.mocked(getTrainRuns)
      .mockResolvedValueOnce({ items: [run('a')], total: 2, next_cursor: 'c1' } as never)
      .mockResolvedValueOnce({ items: [run('b')], total: 2, next_cursor: null } as never);
    let ctl!: ReturnType<typeof createTrainRunsController>;
    cleanup = $effect.root(() => {
      ctl = createTrainRunsController();
    });
    flushSync();
    await vi.advanceTimersByTimeAsync(0);
    expect(ctl.runs.map((r) => r.job_id)).toEqual(['a']);
    expect(ctl.runsHasMore).toBe(true);

    await ctl.loadMoreRuns();
    expect(vi.mocked(getTrainRuns).mock.calls[1]).toEqual([expect.any(Number), 'c1']);
    expect(ctl.runs.map((r) => r.job_id)).toEqual(['a', 'b']);
    expect(ctl.runsHasMore).toBe(false);
  });
});
