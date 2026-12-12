import { describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import { videoView } from '$lib/test/fixtures/processingVideo';
import {
  VideoProcessingEditor,
  type VideoProcessingDeps,
} from '$lib/processing/videoProcessingController.svelte';
import VideoProcessing from './VideoProcessing.svelte';

vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));

const q = (el: HTMLElement, id: string) =>
  el.querySelector<HTMLElement>(`[data-testid="${id}"]`);

function editorOf(over: Partial<VideoProcessingDeps> = {}) {
  const deps: VideoProcessingDeps = {
    get: vi.fn(async () => videoView()),
    put: vi.fn(async () => videoView('full', { revision: 6 })),
    preview: vi.fn(async () => videoView()),
    debounceMs: 0,
    ...over,
  };
  return { deps, editor: new VideoProcessingEditor(deps) };
}

async function mounted(over: Partial<VideoProcessingDeps> = {}) {
  const { deps, editor } = editorOf(over);
  const el = mountUi(VideoProcessing, { editor });
  await vi.waitFor(() => {
    flushSync();
    expect(q(el, 'video-processing-custom')).not.toBeNull();
  });
  return { deps, editor, el };
}

describe('VideoProcessing', () => {
  it('renders the served presets, rows, detector and intervals', async () => {
    const { el } = await mounted();
    expect(q(el, 'preset-card-full')).not.toBeNull();
    expect(q(el, 'preset-card-find_in_videos')).not.toBeNull();
    expect(q(el, 'preset-card-custom')).toBeNull();
    expect(q(el, 'stage-row-detect')!.textContent).toContain('Find objects');
    expect(q(el, 'detector-picker')).not.toBeNull();
    expect(
      el.querySelectorAll('[data-testid="interval-picker"] [role="radio"]'),
    ).toHaveLength(4);
  });

  it('shows the served reason of a task this server cannot run', async () => {
    const { el } = await mounted();
    const pose = videoView().stage_rows.find((row) => row.stage === 'pose')!;
    expect(pose.available).toBe(false);
    expect(q(el, 'stage-unavailable-pose')!.textContent).toContain(
      pose.unavailable_reason!,
    );
    expect(q(el, 'stage-switch-pose')!.hasAttribute('disabled')).toBe(true);
  });

  it('draws the served not-followed lines and the faces-off reason', async () => {
    const { el } = await mounted({
      get: vi.fn(async () => videoView('faces_off_not_followed')),
    });
    expect(q(el, 'video-not-followed')!.textContent).toContain(
      'Videos read text although new photos do not.',
    );
    expect(q(el, 'stage-unavailable-faces')!.textContent).toContain(
      'Face recognition is off for this server.',
    );
  });

  it('hides the detector while the served stages have detect off', async () => {
    const full = videoView();
    const { el } = await mounted({
      get: vi.fn(async () => ({ ...full, stages: { ...full.stages, detect: false } })),
    });
    expect(q(el, 'detector-picker')).toBeNull();
  });

  it('shows the served effect of a preview as a warning', async () => {
    const v = videoView();
    const { el } = await mounted({
      preview: vi.fn(async () => ({
        ...v,
        effects: [{ ...v.effects[0]!, available: false, sentence: 'Served: lost.' }],
      })),
    });
    q(el, 'stage-switch-ocr')!.click();
    await vi.waitFor(() => {
      flushSync();
      expect(q(el, 'processing-effects')!.textContent).toContain('Served: lost.');
    });
  });

  it('shows the served refusal and keeps Save off', async () => {
    const { ApiError } = await import('$lib/api_errors');
    const { el } = await mounted({
      preview: vi.fn(async () =>
        Promise.reject(
          new ApiError(
            422,
            'x',
            { detail: { error: 'processing_invalid', message: 'Served: no.' } },
            'Served: no.',
          ),
        ),
      ),
    });
    q(el, 'stage-switch-detect')!.click();
    await vi.waitFor(() => {
      flushSync();
      expect(q(el, 'video-processing-refusal')!.textContent).toContain('Served: no.');
    });
    const save = q(el, 'video-processing-actions')!.querySelector('.btn-primary')!;
    expect(save.getAttribute('aria-disabled')).toBe('true');
  });

  it('saves only after the confirm, against the revision read', async () => {
    const { deps, el } = await mounted();
    q(el, 'video-keep-stills')!.click();
    await vi.waitFor(() => {
      flushSync();
      expect(
        q(el, 'video-processing-actions')!
          .querySelector('.btn-primary')!
          .getAttribute('aria-disabled'),
      ).not.toBe('true');
    });
    q(el, 'video-processing-actions')!
      .querySelector<HTMLElement>('.btn-primary')!
      .click();
    flushSync();
    expect(deps.put).not.toHaveBeenCalled();
    const confirm = [
      ...document.querySelectorAll<HTMLButtonElement>('[role="dialog"] button'),
    ].find((b) => b.textContent?.trim() === 'Save')!;
    confirm.click();
    await vi.waitFor(() => expect(deps.put).toHaveBeenCalledOnce());
    expect(deps.put).toHaveBeenCalledWith(
      expect.objectContaining({ keep_stills: true, expected_revision: 5 }),
    );
  });

  it('shows a failed load and reads again on retry', async () => {
    const get = vi
      .fn()
      .mockRejectedValueOnce(new Error('down'))
      .mockResolvedValue(videoView());
    const { editor } = editorOf({ get });
    const el = mountUi(VideoProcessing, { editor });
    await vi.waitFor(() => {
      flushSync();
      expect(el.textContent).toContain('Video processing did not load');
    });
    [...el.querySelectorAll('button')]
      .find((b) => b.textContent?.trim() === 'Retry')!
      .click();
    await vi.waitFor(() => {
      flushSync();
      expect(q(el, 'preset-card-full')).not.toBeNull();
    });
    expect(get).toHaveBeenCalledTimes(2);
  });

  it('shows the served engine note of a task and the served waiting videos', async () => {
    const v = videoView();
    const { el } = await mounted({
      get: vi.fn(async () => ({
        ...v,
        stage_rows: v.stage_rows.map((r) =>
          r.stage === 'ocr'
            ? { ...r, engine_note: 'Served: no engine runs this set.' }
            : r,
        ),
        waiting: [
          { reason: 'model_missing', sentence: 'Served: 4 videos wait.', videos: 4 },
        ],
      })),
    });
    expect(q(el, 'stage-engine-note-ocr')!.textContent).toContain(
      'Served: no engine runs this set.',
    );
    expect(q(el, 'stage-engine-note-detect')).toBeNull();
    expect(q(el, 'video-waiting')!.textContent).toContain('Served: 4 videos wait.');
  });

  it('offers the served backfill steps after a save and runs one', async () => {
    const v = videoView();
    const step = {
      stage: 'ocr' as const,
      sentence: 'Served: read text in earlier videos.',
      action: 'videos_reanalyse' as const,
      request: { missing_stage: 'ocr' as const },
    };
    const { el } = await mounted({
      put: vi.fn(async () => ({ ...v, revision: 6, backfill: [step] })),
    });
    q(el, 'video-keep-stills')!.click();
    await vi.waitFor(() => {
      flushSync();
      expect(
        q(el, 'video-processing-actions')!
          .querySelector('.btn-primary')!
          .getAttribute('aria-disabled'),
      ).not.toBe('true');
    });
    q(el, 'video-processing-actions')!
      .querySelector<HTMLElement>('.btn-primary')!
      .click();
    flushSync();
    [...document.querySelectorAll<HTMLButtonElement>('[role="dialog"] button')]
      .find((b) => b.textContent?.trim() === 'Save')!
      .click();
    await vi.waitFor(() => {
      flushSync();
      expect(q(el, 'video-backfill-step-ocr')!.textContent).toContain(
        'Served: read text in earlier videos.',
      );
    });
    expect(q(el, 'video-backfill-run-ocr')).not.toBeNull();
  });
});
