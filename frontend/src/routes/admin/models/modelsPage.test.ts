/** `/admin/models` mounted against stubbed reads: the list first, the upload form behind a button. */
import { flushSync } from 'svelte';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import { servedCatalog, UPLOADED } from '$lib/test/fixtures/modelCatalog';
import { capabilitiesStore } from '$stores/capabilities.svelte';

vi.mock('$lib/models/modelCatalog', async (original) => ({
  ...(await original<typeof import('$lib/models/modelCatalog')>()),
  getModelCatalog: vi.fn(),
}));
vi.mock('$lib/api_models', () => ({
  uploadDetector: vi.fn(),
  getExportTask: vi.fn(),
  loadServedModel: vi.fn(),
  unloadServedModel: vi.fn(),
  deleteServedModel: vi.fn(),
}));
vi.mock('$lib/settings/hubProject', () => ({ hubProject: () => ({ slug: 'lib' }) }));
import * as catalog from '$lib/models/modelCatalog';
import * as api from '$lib/api_models';
import ModelsPage from './+page.svelte';

const q = (id: string) =>
  document.body.querySelector<HTMLElement>(`[data-testid="${id}"]`);
const tick = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};

beforeEach(() => {
  capabilitiesStore.reset();
  capabilitiesStore.doc = {
    footprint: 'small',
    tiers: [],
    gpu: null,
    features: [],
  } as never;
  vi.mocked(catalog.getModelCatalog).mockReset().mockResolvedValue(servedCatalog());
});

describe('/admin/models', () => {
  it('lists the models with the card and the served lines, the form closed', async () => {
    mountUi(ModelsPage);
    await tick();
    expect(q('model-catalog')).not.toBeNull();
    expect(q('card-memory')).not.toBeNull();
    expect(document.body.textContent).toContain(
      'Only YOLO object detectors can be uploaded.',
    );
    expect(document.body.textContent).toContain(
      'A change applies to jobs that start after it.',
    );
    expect(q('detector-form')).toBeNull();
  });

  it('the button opens the upload form, and a finished upload reads the list again', async () => {
    vi.mocked(api.uploadDetector).mockResolvedValue({ task_id: 't1' } as never);
    vi.mocked(api.getExportTask).mockResolvedValue({
      task_id: 't1',
      served_name: 'widgets_v1',
      status: 'completed',
      message: 'Model ready',
      task: 'detect',
    } as never);
    mountUi(ModelsPage);
    await tick();
    const open = q('add-detector-open')!;
    expect(open.getAttribute('aria-expanded')).toBe('false');
    open.click();
    flushSync();
    expect(open.getAttribute('aria-expanded')).toBe('true');
    const input = document.body.querySelector<HTMLInputElement>('input[type="file"]')!;
    Object.defineProperty(input, 'files', {
      value: [new File(['x'], 'w.onnx')],
      configurable: true,
    });
    input.dispatchEvent(new Event('change', { bubbles: true }));
    const purpose = q('detector-purpose') as HTMLInputElement;
    purpose.value = 'finds widgets';
    purpose.dispatchEvent(new Event('input', { bubbles: true }));
    flushSync();
    q('detector-submit')!.click();
    await tick();
    await tick();
    expect(q('detector-done')!.textContent).toContain('Task: detect');
    expect(catalog.getModelCatalog).toHaveBeenCalledTimes(2);
  });

  it('deleting asks first and sends nothing until confirmed', async () => {
    vi.mocked(api.deleteServedModel).mockResolvedValue({ message: 'deleted' } as never);
    mountUi(ModelsPage);
    await tick();
    q(`model-delete-${UPLOADED.name}`)!.click();
    flushSync();
    expect(api.deleteServedModel).not.toHaveBeenCalled();
    document.body
      .querySelector<HTMLButtonElement>('[role="dialog"] button.btn-danger')!
      .click();
    await tick();
    expect(api.deleteServedModel).toHaveBeenCalledWith(UPLOADED.name);
  });

  it('the answer to a deleted model, whose row is gone, is said on the page', async () => {
    vi.mocked(api.deleteServedModel).mockResolvedValue({
      message: 'deleted it',
    } as never);
    vi.mocked(catalog.getModelCatalog)
      .mockResolvedValueOnce(servedCatalog())
      .mockResolvedValue(
        servedCatalog({
          models: servedCatalog().models.filter((m) => m.name !== UPLOADED.name),
        }),
      );
    mountUi(ModelsPage);
    await tick();
    q(`model-delete-${UPLOADED.name}`)!.click();
    flushSync();
    document.body
      .querySelector<HTMLButtonElement>('[role="dialog"] button.btn-danger')!
      .click();
    await tick();
    await tick();
    expect(q('model-action-note')!.textContent).toContain('deleted it');
  });

  it('a list that does not load says so and can be tried again', async () => {
    vi.mocked(catalog.getModelCatalog).mockRejectedValueOnce(new Error('down'));
    mountUi(ModelsPage);
    await tick();
    expect(q('error-state')).not.toBeNull();
    q('error-state')!.querySelector('button')!.click();
    await tick();
    expect(q('model-catalog')).not.toBeNull();
  });
});
