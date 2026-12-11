/**
 * The import options carry the same "Skip for this run" list as the other dialogs: a ticked
 * stage lands in `options.stages` (each `false`), and unticking removes the field.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import ImportOptions from './ImportOptions.svelte';
import { ImportWizard } from '$lib/datasets/importWizardController.svelte';
import { formatsFixture } from '$lib/test/fixtures/datasetImport';
import { processingView } from '$lib/test/fixtures/processing';

vi.mock('$lib/api_processing', () => ({ getProcessing: vi.fn() }));
import { getProcessing } from '$lib/api_processing';

let target: HTMLDivElement;
let instance: Record<string, unknown> | undefined;

afterEach(() => {
  if (instance) unmount(instance);
  instance = undefined;
  target?.remove();
});

const byId = (id: string) =>
  target.querySelector<HTMLInputElement>(`[data-testid="${id}"]`);

describe('ImportOptions skip stages', () => {
  it('writes the ticked stages to options.stages and clears them when unticked', async () => {
    vi.mocked(getProcessing).mockResolvedValue(processingView());
    const wizard = new ImportWizard({ previewDataset: vi.fn() });
    target = document.createElement('div');
    document.body.appendChild(target);
    instance = mount(ImportOptions, {
      target,
      props: { wizard, formats: formatsFixture() },
    });
    await vi.waitFor(() => {
      flushSync();
      expect(byId('skip-stage-ocr')).not.toBeNull();
    });
    byId('skip-stage-ocr')!.click();
    flushSync();
    expect(wizard.options.stages).toEqual({ ocr: false });
    byId('skip-stage-ocr')!.click();
    flushSync();
    expect(wizard.options.stages).toBeUndefined();
  });
});
