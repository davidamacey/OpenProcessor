import { describe, expect, it, vi } from 'vitest';
import type { JobRefWire } from '$contracts/ts/libraryWire';
import { ApiError } from '$lib/api_errors';
import type { JobView } from '$lib/types_jobs';
import { MemoriesBuild } from './memoriesBuild.svelte';

const ref: JobRefWire = {
  kind: 'library_memories_build',
  kind_label: 'Make memories',
  id: 'job-1',
  label: 'Make memories',
  started_at: null,
};
const job = (over: Partial<JobView>): JobView =>
  ({
    id: 'job-1',
    status: 'completed',
    progress: {},
    result: null,
    error_message: null,
    ...over,
  }) as JobView;

function build(finished: JobView, updates: JobView[] = []) {
  const follow = vi.fn(async (_id: string, o: { onUpdate?: (j: JobView) => void }) => {
    for (const u of updates) o.onUpdate?.(u);
    return finished;
  });
  const start = vi.fn(async () => ref);
  return { start, follow, ctrl: new MemoriesBuild({ start, follow }) };
}

describe('MemoriesBuild', () => {
  it('follows the job it queued and says how many memories it made', async () => {
    const { ctrl, start, follow } = build(
      job({ result: { created: 3, rebuilt: 0, kinds: ['trip'] } }),
    );
    const made = vi.fn();
    ctrl.onmade = made;
    await ctrl.run();
    expect(start).toHaveBeenCalledTimes(1);
    expect(follow).toHaveBeenCalledWith('job-1', expect.anything());
    expect(ctrl.phase).toBe('done');
    expect(ctrl.outcome).toBe('Made 3 memories');
    expect(ctrl.label).toBe('Make memories');
    expect(made).toHaveBeenCalledTimes(1);
  });

  it('says "Made 1 memory" and counts the ones it rebuilt', async () => {
    const { ctrl } = build(job({ result: { created: 1, rebuilt: 2 } }));
    await ctrl.run();
    expect(ctrl.outcome).toBe('Made 1 memory, updated 2');
  });

  it.each([
    ['up_to_date', 'Your memories are up to date: there is nothing new to make.'],
    ['too_few_photos', 'Not enough photos yet: a memory needs at least 5 photos.'],
    ['paused', 'The build was paused before it finished.'],
    ['memories_off', 'Memories are switched off in the library settings.'],
  ])('shows the served sentence of the outcome %s', async (outcome, sentence) => {
    const { ctrl } = build(
      job({ result: { created: 0, rebuilt: 0, outcome, sentence } }),
    );
    await ctrl.run();
    expect(ctrl.phase).toBe('done');
    expect(ctrl.outcome).toBe(sentence);
  });

  it('keeps its own count line for a build that made memories', async () => {
    const { ctrl } = build(
      job({
        result: { created: 2, rebuilt: 0, outcome: 'made', sentence: 'Made 2 memories.' },
      }),
    );
    await ctrl.run();
    expect(ctrl.outcome).toBe('Made 2 memories');
  });

  it('says plainly when nothing was made', async () => {
    const { ctrl } = build(job({ result: { created: 0, rebuilt: 0 } }));
    await ctrl.run();
    expect(ctrl.phase).toBe('done');
    expect(ctrl.outcome).toBe('No new memories were made');
  });

  it('shows the served progress while the job runs', async () => {
    const seen: Array<string | null> = [];
    const follow = vi.fn(async (_id: string, o: { onUpdate?: (j: JobView) => void }) => {
      o.onUpdate?.(job({ status: 'queued', progress: {} }));
      seen.push(ctrl.progress);
      o.onUpdate?.(
        job({ status: 'running', progress: { done: 2, total: 5, stage: 'memories' } }),
      );
      seen.push(ctrl.progress);
      return job({ result: { created: 2, rebuilt: 0 } });
    });
    const ctrl = new MemoriesBuild({ start: async () => ref, follow });
    await ctrl.run();
    expect(seen).toEqual([null, '2 of 5']);
    expect(ctrl.progress).toBeNull();
  });

  it('shows the served refusal when the build cannot start', async () => {
    const start = vi.fn(async () => {
      throw new ApiError(
        409,
        'memories/build',
        {
          detail: {
            error: 'memories_disabled',
            message: 'memories are switched off in the library settings',
          },
        },
        'refused',
      );
    });
    const follow = vi.fn();
    const ctrl = new MemoriesBuild({ start, follow });
    await ctrl.run();
    expect(ctrl.phase).toBe('failed');
    expect(ctrl.failure).toBe('memories are switched off in the library settings');
    expect(follow).not.toHaveBeenCalled();
  });

  it('shows the served error of a job that failed', async () => {
    const { ctrl } = build(
      job({ status: 'failed', error_message: 'The worker stopped' }),
    );
    await ctrl.run();
    expect(ctrl.phase).toBe('failed');
    expect(ctrl.failure).toBe('The worker stopped');
  });

  it('does not queue a second build while one is running', async () => {
    let release: (j: JobView) => void = () => {};
    const follow = vi.fn(() => new Promise<JobView>((r) => (release = r)));
    const start = vi.fn(async () => ref);
    const ctrl = new MemoriesBuild({ start, follow });
    const first = ctrl.run();
    await ctrl.run();
    expect(start).toHaveBeenCalledTimes(1);
    release(job({ result: { created: 0, rebuilt: 0 } }));
    await first;
  });
});
