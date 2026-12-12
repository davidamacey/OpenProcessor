import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';

const buildMemories = vi.fn();
vi.mock('$lib/api_libraryMemories', () => ({
  buildMemories: (...a: unknown[]) => buildMemories(...a),
}));
const getJob = vi.fn();
vi.mock('$lib/api_jobs', () => ({ getJob: (...a: unknown[]) => getJob(...a) }));

import BuildMemories from './BuildMemories.svelte';

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const ref = {
  kind: 'library_memories_build',
  kind_label: 'Make memories',
  id: 'job-1',
  label: 'Make memories',
  started_at: null,
};
const q = (root: HTMLElement, id: string) =>
  root.querySelector<HTMLElement>(`[data-testid="${id}"]`);

beforeEach(() => {
  buildMemories.mockReset();
  getJob.mockReset();
});

describe('BuildMemories', () => {
  it('queues the build, follows the job and says how many memories it made', async () => {
    buildMemories.mockResolvedValue(ref);
    getJob.mockResolvedValue({
      id: 'job-1',
      status: 'completed',
      progress: {},
      result: { created: 4, rebuilt: 0 },
    });
    const onmade = vi.fn();
    const root = mountUi(BuildMemories, { onmade });
    q(root, 'build-memories-run')!.click();
    await vi.waitFor(() =>
      expect(q(root, 'build-memories-status')!.textContent).toContain('Made 4 memories'),
    );
    expect(buildMemories).toHaveBeenCalledWith(null);
    expect(onmade).toHaveBeenCalledTimes(1);
  });

  it('shows the served progress while the job runs', async () => {
    buildMemories.mockResolvedValue(ref);
    getJob.mockResolvedValue({
      id: 'job-1',
      status: 'running',
      progress: { done: 1, total: 3, stage: 'memories' },
      result: null,
    });
    const root = mountUi(BuildMemories, {});
    q(root, 'build-memories-run')!.click();
    await vi.waitFor(() =>
      expect(q(root, 'build-memories-status')!.textContent).toContain(
        'Make memories: 1 of 3',
      ),
    );
    expect(q(root, 'build-memories-run')!.hasAttribute('disabled')).toBe(true);
  });

  it('shows the served refusal in the status line', async () => {
    const { ApiError } = await import('$lib/api_errors');
    buildMemories.mockRejectedValue(
      new ApiError(
        409,
        'memories/build',
        { detail: { error: 'job_busy', message: 'A memories build is already running' } },
        'busy',
      ),
    );
    const root = mountUi(BuildMemories, {});
    q(root, 'build-memories-run')!.click();
    await settle();
    await settle();
    expect(q(root, 'build-memories-failure')!.textContent).toContain(
      'A memories build is already running',
    );
  });
});
