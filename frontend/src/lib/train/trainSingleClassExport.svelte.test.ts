/** /train's single-class build: what the person is told when the request has no answer. */
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { exportSingleClass } from '$lib/api_export';
import { ApiError } from '$lib/api_errors';
import { toastStore } from '$stores/toast.svelte';
import type { TrainDatasetController } from './trainDatasetController.svelte';
import { createTrainSingleClassExport } from './trainSingleClassExport.svelte';

vi.mock('$lib/api_export', () => ({
  exportSingleClass: vi.fn(),
  exportSingleClassStatus: vi.fn(),
}));

const spec = { label: 'Widget set', profileName: 'widgets' };

/** The controller over a stand-in picker; `run` builds once and returns both. */
async function run() {
  const dataset = {
    datasetExportSpec: spec,
    datasetExportAvailable: false,
    singleClassExport: { profile_name: 'widgets', export_name: 'older' },
    refreshDataset: vi.fn(async () => {}),
  };
  let exporter!: ReturnType<typeof createTrainSingleClassExport>;
  const stop = $effect.root(() => {
    exporter = createTrainSingleClassExport(dataset as unknown as TrainDatasetController);
  });
  await exporter.runSingleClassExport();
  stop();
  return { exporter, dataset };
}

beforeEach(() => {
  vi.resetAllMocks();
  vi.spyOn(toastStore, 'error').mockImplementation(() => undefined as never);
  vi.spyOn(toastStore, 'success').mockImplementation(() => undefined as never);
  vi.spyOn(toastStore, 'warn').mockImplementation(() => undefined as never);
});

describe('runSingleClassExport', () => {
  it.each([
    ['a gateway timeout', new ApiError(504, '/export/single_class', '<html>504</html>')],
    ['no answer at all', new TypeError('Failed to fetch')],
  ])('%s is not shown as a failed build', async (_name, refusal) => {
    vi.mocked(exportSingleClass).mockRejectedValue(refusal);
    const { exporter } = await run();
    expect(exporter.singleClassExportMessage).toContain('may still be working');
    expect(exporter.singleClassExportMessage).not.toContain('failed');
    expect(toastStore.error).not.toHaveBeenCalled();
    expect(exporter.singleClassExporting).toBe(false);
  });

  it('a refused build is still reported as failed', async () => {
    vi.mocked(exportSingleClass).mockRejectedValue(
      new ApiError(422, '/export/single_class', { detail: 'nothing to export' }),
    );
    const { exporter } = await run();
    expect(exporter.singleClassExportMessage).toBe(
      'Widget set failed: nothing to export',
    );
  });
});

describe('a build that left images out', () => {
  it('shows the warning and does not target the incomplete version', async () => {
    vi.mocked(exportSingleClass).mockResolvedValue({
      status: 'success',
      profile_name: 'widgets',
      export_name: 'newer',
      dataset_sha: 'abc',
      split_counts: {},
      image_count: 5,
      images_not_copied: 2,
      warning: '2 images could not be found or copied and are not in this export.',
    } as never);
    const { exporter, dataset } = await run();
    expect(exporter.singleClassExportMessage).toContain('2 images could not be found');
    expect(exporter.singleClassExportMessage).toContain('newer');
    expect(dataset.singleClassExport.export_name).toBe('older');
    expect(dataset.refreshDataset).toHaveBeenCalled();
    expect(toastStore.success).not.toHaveBeenCalled();
    expect(toastStore.warn).toHaveBeenCalled();
  });
});
