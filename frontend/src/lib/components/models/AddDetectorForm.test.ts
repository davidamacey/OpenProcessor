import { flushSync } from 'svelte';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api_errors';
import { mountUi } from '$lib/test/mountUi';
import { capabilitiesStore } from '$stores/capabilities.svelte';
import type { ExportTaskStatus } from '$lib/types_models';

vi.mock('$lib/api_models', () => ({
  uploadDetector: vi.fn(),
  getExportTask: vi.fn(),
}));
vi.mock('$lib/settings/hubProject', () => ({ hubProject: () => ({ slug: 'lib' }) }));
import * as api from '$lib/api_models';
import AddDetectorForm from './AddDetectorForm.svelte';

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

const onfinished = vi.fn();
const form = () => mountUi(AddDetectorForm, { onfinished });

beforeEach(() => {
  capabilitiesStore.reset();
  capabilitiesStore.doc = {
    footprint: 'small',
    tiers: [],
    gpu: null,
    features: [],
  } as never;
  onfinished.mockReset();
  vi.mocked(api.uploadDetector).mockResolvedValue({ task_id: 't1' } as never);
});

describe('AddDetectorForm', () => {
  it('sends the file, the name and the purpose, shows the task read from the file and says it ended', async () => {
    vi.mocked(api.getExportTask).mockResolvedValue(done({ task: 'detect' }));
    const page = form();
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
    expect(q('detector-done')!.textContent).toContain('Task: detect');
    expect(onfinished).toHaveBeenCalledOnce();
  });

  it('cannot be sent until the purpose is typed', async () => {
    const page = form();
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
    const page = form();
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
    const page = form();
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
    const page = form();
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
    const page = form();
    await tick();
    await pick(page);
    q('detector-submit')!.click();
    await tick();
    await tick();
    expect(q('detector-load-message')!.textContent).toContain('No TensorRT engine');
  });

  it('a capability that is off shows its sentence and no form', async () => {
    caps([{ name: 'model_upload', available: false, words: 'Uploads are off here.' }]);
    form();
    await tick();
    expect(q('detector-off')!.textContent).toContain('Uploads are off here.');
    expect(q('detector-submit')).toBeNull();
  });

  it('links the places a detector is used, once a model is ready', async () => {
    vi.mocked(api.getExportTask).mockResolvedValue(done());
    const page = form();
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
});
