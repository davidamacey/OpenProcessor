import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api_errors';
import { videoView } from '$lib/test/fixtures/processingVideo';
import {
  VideoProcessingEditor,
  type VideoProcessingDeps,
} from './videoProcessingController.svelte';

function deps(over: Partial<VideoProcessingDeps> = {}): VideoProcessingDeps {
  return {
    get: vi.fn(async () => videoView()),
    put: vi.fn(async () => videoView('full', { revision: 6 })),
    preview: vi.fn(async () => videoView()),
    debounceMs: 0,
    ...over,
  };
}

async function loaded(d: VideoProcessingDeps) {
  const ed = new VideoProcessingEditor(d);
  await ed.load();
  return ed;
}

describe('VideoProcessingEditor', () => {
  it('previews a preset pick with the current detector, classes and interval', async () => {
    const served = videoView('custom_detector_classes');
    const d = deps({ get: vi.fn(async () => served) });
    const ed = await loaded(d);
    await ed.pickPreset('find_in_videos');
    expect(d.preview).toHaveBeenCalledWith(
      {
        preset: 'find_in_videos',
        stages: null,
        detector: 'yolo11n',
        classes: ['chair'],
        sample_every_s: 2,
        keep_stills: false,
      },
      expect.anything(),
    );
  });

  it('sends the whole served stage set when one stage is switched', async () => {
    const d = deps();
    const ed = await loaded(d);
    await ed.toggle('ocr', false);
    const body = vi.mocked(d.preview).mock.calls[0]![0];
    expect(body.preset).toBeNull();
    expect(body.stages).toEqual({ ...videoView().stages, ocr: false });
  });

  it('clears the classes when the detector changes, and keeps what else was set', async () => {
    const served = videoView('custom_detector_classes');
    const d = deps({ get: vi.fn(async () => served) });
    const ed = await loaded(d);
    await ed.setDetector('default_detector');
    expect(vi.mocked(d.preview).mock.calls[0]![0]).toMatchObject({
      detector: 'default_detector',
      classes: [],
      sample_every_s: 2,
    });
  });

  it('adds and removes a class name from the draft', async () => {
    const d = deps({
      preview: vi.fn(async () => videoView('custom_detector_classes')),
    });
    const ed = await loaded(d);
    await ed.toggleClass('bottle', true);
    expect(ed.draft?.classes).toEqual(['bottle']);
    await ed.toggleClass('bottle', false);
    expect(ed.draft?.classes).toEqual([]);
  });

  it('shows the served refusal and cannot save while it stands', async () => {
    const refused = new ApiError(
      422,
      'http://x/processing/video/preview',
      { detail: { error: 'processing_invalid', message: 'Served: not that interval.' } },
      'Served: not that interval.',
    );
    const d = deps({ preview: vi.fn(async () => Promise.reject(refused)) });
    const ed = await loaded(d);
    await ed.setInterval(7);
    expect(ed.refusal).toContain('Served: not that interval.');
    expect(ed.canSave).toBe(false);
    expect(await ed.save()).toBe(false);
    expect(d.put).not.toHaveBeenCalled();
  });

  it('saves the draft against the revision read and adopts the served answer', async () => {
    const d = deps();
    const ed = await loaded(d);
    await ed.setKeepStills(true);
    expect(await ed.save()).toBe(true);
    expect(d.put).toHaveBeenCalledWith(
      expect.objectContaining({ keep_stills: true, expected_revision: 5 }),
    );
    expect(ed.view?.revision).toBe(6);
    expect(ed.dirty).toBe(false);
  });

  it('keeps the draft on a revision conflict', async () => {
    const conflict = new ApiError(
      409,
      'http://x/processing/video',
      { detail: { error: 'revision_conflict', message: 'Served: changed meanwhile.' } },
      'Served: changed meanwhile.',
    );
    const d = deps({ put: vi.fn(async () => Promise.reject(conflict)) });
    const ed = await loaded(d);
    await ed.setInterval(1);
    expect(await ed.save()).toBe(false);
    expect(ed.conflict).toBe(true);
    expect(ed.dirty).toBe(true);
  });
});
