import { describe, expect, it, vi } from 'vitest';
import type { VideoBackfillStep } from '$contracts/ts/curationWire';
import type { VideoReanalysisLoss } from '$contracts/ts/libraryWire';
import type { JobView } from '$lib/types_jobs';
import {
  VideoBackfillRunner,
  type VideoBackfillDeps,
} from './videoBackfillRunner.svelte';

const step: VideoBackfillStep = {
  stage: 'ocr',
  sentence: 'Read text in the videos analyzed without it.',
  action: 'videos_reanalyse',
  request: { missing_stage: 'ocr' },
};
const loss: VideoReanalysisLoss = {
  kind: 'detector_replaced',
  stage: 'detect',
  sentence: 'Served: 3 videos left alone.',
  videos: 3,
};
const started = {
  kind: 'library_video_analyse',
  kind_label: 'Video analysis',
  id: 'j1',
  label: 'Video analysis',
  started_at: null,
  videos: 12,
  skipped: [loss],
  more_remain: true,
};
const job = (status: JobView['status'], error: string | null = null) =>
  ({ id: 'j1', status, error_message: error }) as JobView;

function deps(over: Partial<VideoBackfillDeps> = {}): VideoBackfillDeps {
  return {
    analyse: vi.fn(async () => started),
    follow: vi.fn(async (_id, opts) => {
      opts?.onUpdate?.(job('running'));
      return job('completed');
    }),
    ...over,
  };
}

describe('VideoBackfillRunner', () => {
  it('posts the served missing_stage with no confirmation and follows the job', async () => {
    const d = deps();
    const r = new VideoBackfillRunner(d);
    await r.run(step);
    expect(d.analyse).toHaveBeenCalledWith(
      { selection: null, missing_stage: 'ocr', choice: null, confirm_losses: false },
      expect.anything(),
    );
    expect(d.follow).toHaveBeenCalledWith('j1', expect.anything());
    expect(r.states['ocr']).toEqual({
      phase: 'finished',
      status: 'completed',
      error: null,
      skipped: [loss],
      moreRemain: true,
    });
  });

  it('finishes with the served losses when no job was started', async () => {
    const d = deps({
      analyse: vi.fn(async () => ({
        videos: 0 as const,
        skipped: [loss],
        more_remain: false,
      })),
    });
    const r = new VideoBackfillRunner(d);
    await r.run(step);
    expect(d.follow).not.toHaveBeenCalled();
    expect(r.states['ocr']).toEqual({
      phase: 'finished',
      status: null,
      error: null,
      skipped: [loss],
      moreRemain: false,
    });
  });

  it('shows the served error when the request is refused, and ignores a press while busy', async () => {
    const d = deps({
      analyse: vi.fn(async () => Promise.reject(new Error('Served: no.'))),
    });
    const r = new VideoBackfillRunner(d);
    await r.run(step);
    expect(r.states['ocr']).toMatchObject({ phase: 'failed' });
    r.states['ocr'] = { phase: 'running', status: 'running' };
    await r.run(step);
    expect(d.analyse).toHaveBeenCalledTimes(1);
  });
});
