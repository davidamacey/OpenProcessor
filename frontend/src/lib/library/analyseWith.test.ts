import { describe, expect, it, vi } from 'vitest';
import type { VideoReanalysisLoss } from '$contracts/ts/libraryWire';
import { ApiError } from '$lib/api_errors';
import { videoView } from '$lib/test/fixtures/processingVideo';
import { AnalyseWith, type AnalyseWithDeps } from './analyseWith.svelte';

const part = { image_ids: ['v1', 'v2'], filter: null, buckets: null };
const loss: VideoReanalysisLoss = {
  kind: 'detector_replaced',
  stage: 'detect',
  sentence: 'Served: another detector replaces the objects of 3 videos.',
  videos: 3,
};
const started = {
  kind: 'library_video_analyse',
  kind_label: 'Video analysis',
  id: 'j1',
  label: 'Video analysis',
  started_at: null,
  videos: 2,
  skipped: [],
  more_remain: false,
};

function make(over: Partial<AnalyseWithDeps> = {}) {
  const deps: AnalyseWithDeps = {
    analyse: vi.fn(async () => started),
    preview: vi.fn(async () => ({ videos: 2, losses: [], more_remain: false })),
    debounceMs: 0,
    ...over,
  };
  const ctl = new AnalyseWith(
    part,
    {
      get: vi.fn(async () => videoView()),
      put: vi.fn(),
      preview: vi.fn(async () => videoView()),
      debounceMs: 0,
    },
    deps,
  );
  return { deps, ctl };
}

const settled = (ctl: AnalyseWith) =>
  vi.waitFor(() => expect(ctl.previewing).toBe(false));

describe('AnalyseWith', () => {
  it('asks for the library default with the selection and no confirmation', async () => {
    const { deps, ctl } = make();
    ctl.refreshPreview();
    await vi.waitFor(() => expect(ctl.preview).not.toBeNull());
    expect(deps.preview).toHaveBeenCalledWith(
      {
        selection: part,
        missing_stage: null,
        choice: { library_default: true },
        confirm_losses: false,
      },
      expect.anything(),
    );
    await ctl.start();
    expect(deps.analyse).toHaveBeenCalledWith(
      expect.objectContaining({ confirm_losses: false }),
    );
    expect(ctl.started).toEqual(started);
  });

  it('shows the served losses first and sends confirm_losses only after the confirm', async () => {
    const { deps, ctl } = make({
      preview: vi.fn(async () => ({ videos: 2, losses: [loss], more_remain: false })),
    });
    ctl.refreshPreview();
    await vi.waitFor(() => expect(ctl.preview).not.toBeNull());
    await ctl.start();
    expect(ctl.step).toBe('confirm');
    expect(ctl.losses).toEqual([loss]);
    expect(deps.analyse).not.toHaveBeenCalled();
    await ctl.confirm();
    expect(deps.analyse).toHaveBeenCalledWith(
      expect.objectContaining({ confirm_losses: true }),
    );
    expect(ctl.started).not.toBeNull();
  });

  it('lands on the confirm step with the rows of a 409 the preview did not foresee', async () => {
    const analyse = vi
      .fn()
      .mockRejectedValueOnce(
        new ApiError(409, 'x', {
          detail: {
            error: 'reanalysis_drops_outputs',
            message: 'Served.',
            losses: [loss],
          },
        }),
      )
      .mockResolvedValueOnce(started);
    const { ctl } = make({ analyse });
    ctl.refreshPreview();
    await vi.waitFor(() => expect(ctl.preview).not.toBeNull());
    await ctl.start();
    expect(ctl.step).toBe('confirm');
    expect(ctl.losses).toEqual([loss]);
    expect(ctl.error).toBeNull();
    await ctl.confirm();
    expect(analyse).toHaveBeenLastCalledWith(
      expect.objectContaining({ confirm_losses: true }),
    );
  });

  it('shows the served sentence of a refused request and cannot start', async () => {
    const { deps, ctl } = make({
      preview: vi.fn(async () =>
        Promise.reject(
          new ApiError(422, 'x', {
            detail: { error: 'x', message: 'Served: no videos.' },
          }),
        ),
      ),
    });
    ctl.refreshPreview();
    await settled(ctl);
    await vi.waitFor(() => expect(ctl.refusal).toBe('Served: no videos.'));
    expect(ctl.canStart).toBe(false);
    await ctl.start();
    expect(deps.analyse).not.toHaveBeenCalled();
  });

  it('sends the picked set as the choice once the editor has read the library view', async () => {
    const { deps, ctl } = make();
    ctl.setMode('custom');
    await ctl.editor.load();
    await ctl.editor.setKeepStills(true);
    ctl.refreshPreview();
    await vi.waitFor(() => expect(ctl.preview).not.toBeNull());
    const [body] = (deps.preview as ReturnType<typeof vi.fn>).mock.calls.at(-1)!;
    expect(body.choice).toMatchObject({ keep_stills: true, preset: null });
    expect(body.choice).not.toHaveProperty('library_default');
  });
});
