import { flushSync } from 'svelte';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api_errors';
import { mountUi } from '$lib/test/mountUi';
import { capabilitiesStore } from '$stores/capabilities.svelte';
import type { ExportTaskStatus } from '$lib/types_models';

vi.mock('$lib/api_models', () => ({
  uploadDetector: vi.fn(),
  getExportTask: vi.fn(),
  listExportTasks: vi.fn(),
  listServedModels: vi.fn(),
  loadServedModel: vi.fn(),
  unloadServedModel: vi.fn(),
  deleteServedModel: vi.fn(),
}));
vi.mock('$lib/settings/hubProject', () => ({ hubProject: () => ({ slug: 'lib' }) }));
import * as api from '$lib/api_models';
import AddDetectorPage from './AddDetectorPage.svelte';

const q = (id: string) =>
  document.body.querySelector<HTMLElement>(`[data-testid="${id}"]`);
const tick = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};

const done = (over: Partial<ExportTaskStatus> = {}): ExportTaskStatus => ({
  task_id: 't1',
  model_name: 'plates',
  served_name: 'plates',
  status: 'completed',
  progress: 100,
  current_step: 'completed',
  message: 'Model ready',
  created_at: '2026-12-15T10:00:00Z',
  frame_engine_loaded: true,
  class_names: ['widget', 'gadget'],
  ...over,
});

function caps(rows: { name: string; available: boolean; words: string }[]) {
  capabilitiesStore.doc = {
    footprint: 'small',
    tiers: [],
    gpu: null,
    features: rows.map((r) => ({ ...r, label: r.name, reason: null })),
  } as never;
}

function type(id: string, value: string): void {
  const field = q(id) as HTMLInputElement;
  field.value = value;
  field.dispatchEvent(new Event('input', { bubbles: true }));
  flushSync();
}

async function pick(
  page: HTMLElement,
  name = 'plates',
  purpose = 'finds number plates',
): Promise<void> {
  const input = page.querySelector<HTMLInputElement>('input[type="file"]')!;
  const file = new File(['x'], 'plates.onnx');
  Object.defineProperty(input, 'files', { value: [file], configurable: true });
  input.dispatchEvent(new Event('change', { bubbles: true }));
  type('detector-name', name);
  type('detector-purpose', purpose);
}

beforeEach(() => {
  capabilitiesStore.reset();
  capabilitiesStore.doc = {
    footprint: 'small',
    tiers: [],
    gpu: null,
    features: [],
  } as never;
  vi.mocked(api.listServedModels).mockResolvedValue({
    models: [{ name: 'plates', status: 'READY', num_classes: 2 }],
    total: 1,
    frame_engine_status: 'ready',
  });
  vi.mocked(api.listExportTasks).mockResolvedValue([done()]);
  vi.mocked(api.uploadDetector).mockResolvedValue({ task_id: 't1' } as never);
});

describe('AddDetectorPage', () => {
  it('sends the file, the name and the purpose, then shows the finished model with its class names', async () => {
    vi.mocked(api.getExportTask).mockResolvedValue(done());
    const page = mountUi(AddDetectorPage);
    await tick();
    await pick(page);
    q('detector-submit')!.click();
    await tick();
    await tick();
    expect(api.uploadDetector).toHaveBeenCalledWith(
      expect.any(File),
      'plates',
      'finds number plates',
      expect.anything(),
    );
    expect(q('detector-done')!.textContent).toContain('Model ready');
    expect(q('model-row-plates')!.textContent).toContain('widget');
    expect(q('model-row-plates')!.textContent).toContain('gadget');
  });

  it('cannot be sent until the purpose is typed', async () => {
    const page = mountUi(AddDetectorPage);
    await tick();
    await pick(page, 'plates', '   ');
    const submit = q('detector-submit') as HTMLButtonElement;
    const purpose = q('detector-purpose') as HTMLInputElement;
    expect(submit.disabled).toBe(true);
    expect(purpose.required).toBe(true);
    expect(purpose.maxLength).toBe(256);
    type('detector-purpose', 'finds number plates');
    expect(submit.disabled).toBe(false);
  });

  it('shows the server sentence for a taken name', async () => {
    vi.mocked(api.uploadDetector).mockRejectedValue(
      new ApiError(409, '/models/upload', {
        detail: 'A model named plates already exists.',
      }),
    );
    const page = mountUi(AddDetectorPage);
    await tick();
    await pick(page);
    q('detector-submit')!.click();
    await tick();
    expect(q('detector-error')!.textContent).toContain(
      'A model named plates already exists.',
    );
  });

  it('shows the 503 sentence when the export worker is down', async () => {
    vi.mocked(api.uploadDetector).mockRejectedValue(
      new ApiError(503, '/models/upload', { detail: 'Start the export worker first.' }),
    );
    const page = mountUi(AddDetectorPage);
    await tick();
    await pick(page);
    q('detector-submit')!.click();
    await tick();
    expect(q('detector-error')!.textContent).toContain('Start the export worker first.');
  });

  it('a failed job shows its words, whatever its code', async () => {
    vi.mocked(api.getExportTask).mockResolvedValue(
      done({
        status: 'failed',
        error: 'These class names fold to the same name: Widget, widget.',
        error_code: 'class_names_invalid',
        frame_engine_loaded: false,
      }),
    );
    const page = mountUi(AddDetectorPage);
    await tick();
    await pick(page);
    q('detector-submit')!.click();
    await tick();
    await tick();
    expect(q('detector-error')!.textContent).toContain('fold to the same name');
    expect(q('detector-error')!.getAttribute('data-code')).toBe('class_names_invalid');
  });

  it('a finished job whose load was refused shows the load message', async () => {
    vi.mocked(api.getExportTask).mockResolvedValue(
      done({
        frame_engine_loaded: false,
        load_message: 'No TensorRT engine for this model.',
      }),
    );
    const page = mountUi(AddDetectorPage);
    await tick();
    await pick(page);
    q('detector-submit')!.click();
    await tick();
    await tick();
    expect(q('detector-load-message')!.textContent).toContain('No TensorRT engine');
  });

  it('a capability that is off shows its sentence and no form', async () => {
    caps([{ name: 'model_upload', available: false, words: 'Uploads are off here.' }]);
    mountUi(AddDetectorPage);
    await tick();
    expect(q('detector-off')!.textContent).toContain('Uploads are off here.');
    expect(q('detector-submit')).toBeNull();
  });

  it('links the places a detector is used, once a model is ready', async () => {
    vi.mocked(api.getExportTask).mockResolvedValue(done());
    const page = mountUi(AddDetectorPage);
    await tick();
    await pick(page);
    q('detector-submit')!.click();
    await tick();
    await tick();
    const hrefs = [...q('detector-done')!.querySelectorAll('a')].map((a) =>
      a.getAttribute('href'),
    );
    expect(hrefs).toEqual([
      '/p/lib/settings/ingest-policy',
      '/p/lib/settings/processing',
    ]);
  });

  it('deleting asks first and sends nothing until confirmed', async () => {
    vi.mocked(api.deleteServedModel).mockResolvedValue({} as never);
    mountUi(AddDetectorPage);
    await tick();
    q('model-delete-plates')!.click();
    flushSync();
    expect(api.deleteServedModel).not.toHaveBeenCalled();
    document.body
      .querySelector<HTMLButtonElement>('[role="dialog"] button.btn-danger')!
      .click();
    await tick();
    expect(api.deleteServedModel).toHaveBeenCalledWith('plates', expect.anything());
  });

  it('unloads a loaded model', async () => {
    vi.mocked(api.unloadServedModel).mockResolvedValue({
      success: true,
      message: 'ok',
    } as never);
    mountUi(AddDetectorPage);
    await tick();
    q('model-unload-plates')!.click();
    await tick();
    expect(api.unloadServedModel).toHaveBeenCalledWith('plates', expect.anything());
  });
});
