import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api_errors';
import { DetectorUploadController } from '$lib/models/detectorUploadController.svelte';
import type { ExportTaskStatus } from '$lib/types_models';

const task = (over: Partial<ExportTaskStatus> = {}): ExportTaskStatus => ({
  task_id: 't1',
  model_name: 'plates',
  served_name: 'plates',
  status: 'validating',
  progress: 10,
  current_step: 'validating',
  message: 'Checking the file',
  created_at: '2026-12-15T10:00:00Z',
  frame_engine_loaded: false,
  ...over,
});

function make(steps: ExportTaskStatus[], upload = vi.fn()) {
  const getTask = vi.fn();
  for (const s of steps) getTask.mockResolvedValueOnce(s);
  upload.mockResolvedValue({ task_id: 't1' });
  const finished = vi.fn();
  const c = new DetectorUploadController({
    upload,
    getTask,
    wait: () => Promise.resolve(),
    onfinished: finished,
  });
  c.purpose = 'finds number plates';
  return { c, upload, getTask, finished };
}

const file = new File(['x'], 'plates.onnx');

describe('DetectorUploadController', () => {
  it('sends the file, the typed name and the purpose', async () => {
    const { c, upload } = make([
      task({ status: 'completed', frame_engine_loaded: true }),
    ]);
    c.file = file;
    c.name = 'plates';
    await c.submit();
    expect(upload).toHaveBeenCalledWith(file, 'plates', 'finds number plates');
  });

  it('sends nothing without a file', async () => {
    const { c, upload } = make([]);
    await c.submit();
    expect(upload).not.toHaveBeenCalled();
  });

  it('sends nothing without a purpose', async () => {
    const { c, upload } = make([]);
    c.file = file;
    c.purpose = '   ';
    await c.submit();
    expect(upload).not.toHaveBeenCalled();
  });

  it('follows the stages until the job ends, then reports it', async () => {
    const { c, finished, getTask } = make([
      task({ status: 'validating' }),
      task({ status: 'exporting', current_step: 'exporting' }),
      task({ status: 'loading' }),
      task({ status: 'completed', frame_engine_loaded: true, class_names: ['plate'] }),
    ]);
    c.file = file;
    await c.submit();
    expect(getTask).toHaveBeenCalledTimes(4);
    expect(c.phase).toBe('done');
    expect(c.task?.class_names).toEqual(['plate']);
    expect(finished).toHaveBeenCalledOnce();
  });

  it('a failed job keeps its words and its code', async () => {
    const { c } = make([
      task({
        status: 'failed',
        error: 'This is a YOLOv9 model; the served families are YOLO11, YOLO26.',
        error_code: 'family_not_served',
      }),
    ]);
    c.file = file;
    await c.submit();
    expect(c.phase).toBe('failed');
    expect(c.task?.error).toContain('YOLOv9');
    expect(c.task?.error_code).toBe('family_not_served');
  });

  it('a completed job whose load was refused keeps the load message', async () => {
    const { c } = make([
      task({
        status: 'completed',
        frame_engine_loaded: false,
        load_message: 'No engine for it.',
      }),
    ]);
    c.file = file;
    await c.submit();
    expect(c.phase).toBe('done');
    expect(c.task?.load_message).toBe('No engine for it.');
  });

  it('a refused upload shows the server sentence and starts no poll', async () => {
    const { c, upload, getTask } = make([]);
    upload.mockRejectedValue(
      new ApiError(503, '/models/upload', {
        detail: 'The export worker is not running.',
      }),
    );
    c.file = file;
    await c.submit();
    expect(c.phase).toBe('failed');
    expect(c.error).toBe('The export worker is not running.');
    expect(getTask).not.toHaveBeenCalled();
  });

  it('stops after repeated read failures, never loops without bound', async () => {
    const { c, getTask } = make([]);
    getTask.mockRejectedValue(new Error('down'));
    c.file = file;
    await c.submit();
    expect(c.phase).toBe('failed');
    expect(getTask.mock.calls.length).toBeLessThanOrEqual(5);
  });
});
