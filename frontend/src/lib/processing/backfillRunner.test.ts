import { describe, expect, it, vi } from 'vitest';
import type { BackfillStep } from '$contracts/ts/curationWire';
import { servedView } from '$lib/test/fixtures/processing';
import type { JobView } from '$lib/types_jobs';
import { BackfillRunner, type BackfillDeps } from './backfillRunner.svelte';

const steps = servedView('library_saved_with_backfill').backfill;
const step = (stage: string): BackfillStep => steps.find((s) => s.stage === stage)!;
const job = (status: JobView['status'], error: string | null = null) =>
  ({ id: 'j1', status, error_message: error }) as JobView;

function deps(over: Partial<BackfillDeps> = {}): BackfillDeps {
  return {
    reprocess: vi.fn(async () => ({
      dry_run: false,
      scopes: [],
      job: { job_id: 'j1', status: 'queued' },
    })),
    nearDup: vi.fn(async () => ({ job_id: 'j2', kind: 'near_duplicates' })),
    cluster: vi.fn(async () => ({ job_id: 'j3' })),
    follow: vi.fn(async (_id, opts) => {
      opts?.onUpdate?.(job('running'));
      return job('completed');
    }),
    ...over,
  };
}

describe('BackfillRunner', () => {
  it('posts the served reprocess as it is and shows the job status', async () => {
    const d = deps();
    const r = new BackfillRunner(d);
    await r.run(step('detect'), 'library');
    expect(d.reprocess).toHaveBeenCalledWith(
      step('detect').suggested_reprocess,
      expect.anything(),
    );
    expect(d.follow).toHaveBeenCalledWith('j1', expect.anything());
    expect(r.states['detect']).toEqual({
      phase: 'finished',
      status: 'completed',
      error: null,
    });
  });

  it('starts the near-duplicate run for its action, by the project kind', async () => {
    const d = deps();
    const r = new BackfillRunner(d);
    await r.run(step('near_duplicates'), 'library');
    expect(d.nearDup).toHaveBeenCalledWith(
      { level: 'image', mode: 'full' },
      expect.anything(),
    );
    await r.run(step('near_duplicates'), 'workspace');
    expect(d.nearDup).toHaveBeenLastCalledWith(
      { level: 'item', mode: 'full' },
      expect.anything(),
    );
    expect(d.reprocess).not.toHaveBeenCalled();
  });

  it('starts the cluster run for its action', async () => {
    const d = deps();
    await new BackfillRunner(d).run(step('clustering'), 'library');
    expect(d.cluster).toHaveBeenCalledWith('region_box', expect.anything());
  });

  it('shows the served refusal and lets the person press again', async () => {
    const d = deps({
      reprocess: vi.fn().mockRejectedValueOnce(new Error('A job is already running.')),
    });
    const r = new BackfillRunner(d);
    await r.run(step('faces'), 'library');
    expect(r.states['faces']).toEqual({
      phase: 'failed',
      error: 'A job is already running.',
    });
    expect(r.busy('faces')).toBe(false);
  });

  it('shows the error of a job that did not complete', async () => {
    const d = deps({ follow: vi.fn(async () => job('failed', 'Out of memory.')) });
    const r = new BackfillRunner(d);
    await r.run(step('detect'), 'library');
    expect(r.states['detect']).toEqual({
      phase: 'finished',
      status: 'failed',
      error: 'Out of memory.',
    });
  });
});
