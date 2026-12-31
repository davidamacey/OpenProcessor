/** `runExport`: the synchronous export response is rendered as served. */
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { exportStatus, exportYolo, previewExportYolo } from '$lib/api_export';
import { ApiError } from '$lib/api_errors';
import { toastStore } from '$stores/toast.svelte';
import { createExportRunController } from './exportRunController.svelte';

vi.mock('$lib/api_export', () => ({
  exportYolo: vi.fn(),
  exportStatus: vi.fn(),
  previewExportYolo: vi.fn(),
}));

beforeEach(() => {
  vi.resetAllMocks();
  vi.spyOn(toastStore, 'error').mockImplementation(() => undefined as never);
  vi.spyOn(toastStore, 'success').mockImplementation(() => undefined as never);
  vi.spyOn(toastStore, 'info').mockImplementation(() => undefined as never);
  vi.spyOn(toastStore, 'warn').mockImplementation(() => undefined as never);
});

describe('refreshPreview', () => {
  const small = {
    image_count: 1,
    object_count: 1,
    images_dropped_not_fully_labeled: 38,
    images_with_unlabeled_items: 0,
    unlabeled_items_on_exported_images: 0,
    warning: 'Only 1 image would be exported; 38 are left out.',
  };

  it('asks the server for the counts of the current options and serves its warning', async () => {
    vi.mocked(previewExportYolo).mockResolvedValue(small);
    const c = createExportRunController(async () => {});
    c.requireFullyLabeled = true;
    await c.refreshPreview();
    expect(previewExportYolo).toHaveBeenCalledWith(
      expect.objectContaining({
        require_fully_labeled_images: true,
        collapse_near_duplicates: false,
      }),
    );
    expect(c.preview?.warning).toContain('Only 1 image');
    c.dispose();
  });

  it('drops a stale answer when a newer one was asked for', async () => {
    let release: (v: typeof small) => void = () => {};
    vi.mocked(previewExportYolo)
      .mockImplementationOnce(() => new Promise((r) => (release = r)))
      .mockResolvedValueOnce({ ...small, image_count: 9, warning: null });
    const c = createExportRunController(async () => {});
    const first = c.refreshPreview();
    await c.refreshPreview();
    release(small);
    await first;
    expect(c.preview?.image_count).toBe(9);
    c.dispose();
  });

  it('a failed preview shows the failure instead of a count, and never blocks the export', async () => {
    vi.mocked(previewExportYolo).mockRejectedValue(new Error('down'));
    const c = createExportRunController(async () => {});
    await c.refreshPreview();
    expect(c.preview).toBeNull();
    expect(c.previewError).toBe('down');
    c.dispose();
  });

  it('a 409 near_dup_stale shows the stale levels, not the count it had before', async () => {
    vi.mocked(previewExportYolo).mockResolvedValueOnce(small);
    const c = createExportRunController(async () => {});
    await c.refreshPreview();
    expect(c.preview).not.toBeNull();
    const levels = [{ level: 'item', stale_reasons: ['no_run'], pending_count: 152 }];
    vi.mocked(previewExportYolo).mockRejectedValueOnce(
      new ApiError(409, '/export/yolo/preview', {
        detail: { code: 'near_dup_stale', levels },
      }),
    );
    await c.refreshPreview();
    expect(c.preview).toBeNull();
    expect(c.previewError).toBeNull();
    expect(c.nearDup.stale).toEqual(levels);
    vi.mocked(previewExportYolo).mockResolvedValueOnce(small);
    await c.refreshPreview();
    expect(c.nearDup.stale).toEqual([]);
    expect(c.preview).not.toBeNull();
    c.dispose();
  });
});

describe('runExport', () => {
  it('a finished export maps the response onto exportState and reloads the page', async () => {
    vi.mocked(exportYolo).mockResolvedValue({
      status: 'success',
      finished_at: '2026-01-02T00:00:00Z',
      export_name: 'v1',
      image_count: 7,
      object_count: 9,
    } as never);
    const loadAll = vi.fn(async () => {});
    const c = createExportRunController(loadAll);
    c.versionTag = ' v1 ';
    await c.runExport();
    expect(exportYolo).toHaveBeenCalledWith(
      expect.objectContaining({ version_tag: 'v1', require_fully_labeled_images: false }),
    );
    expect(c.exportState).toMatchObject({
      status: 'success',
      last_run: '2026-01-02T00:00:00Z',
      export_name: 'v1',
      error: null,
      image_count: 7,
      object_count: 9,
      split_object_counts: null,
      skipped_items: null,
    });
    expect(c.exportRunning).toBe(false);
    expect(c.exportModalOpen).toBe(true);
    expect(toastStore.success).toHaveBeenCalledWith('Export complete: v1');
    expect(loadAll).toHaveBeenCalledTimes(1);
    c.dispose();
  });

  it('a failed export toasts the served message and records it as the error', async () => {
    vi.mocked(exportYolo).mockResolvedValue({
      status: 'failed',
      message: 'disk full',
    } as never);
    const c = createExportRunController(async () => {});
    await c.runExport();
    expect(c.exportState).toMatchObject({ status: 'failed', error: 'disk full' });
    expect(toastStore.error).toHaveBeenCalledWith('Export failed: disk full');
    expect(c.exportRunning).toBe(false);
  });

  it('an unrecognised status is shown as an info toast', async () => {
    vi.mocked(exportYolo).mockResolvedValue({ status: 'idle' } as never);
    const c = createExportRunController(async () => {});
    await c.runExport();
    expect(toastStore.info).toHaveBeenCalledWith('Export: idle');
    expect(c.exportRunning).toBe(false);
  });

  it('a still-running export keeps running and starts the status poll', async () => {
    vi.useFakeTimers();
    try {
      vi.mocked(exportYolo).mockResolvedValue({ status: 'running' } as never);
      vi.mocked(exportStatus).mockResolvedValue({
        status: 'failed',
        error: 'x',
      } as never);
      const c = createExportRunController(async () => {});
      await c.runExport();
      expect(toastStore.info).toHaveBeenCalledWith('Export started: running');
      expect(c.exportRunning).toBe(true);
      await vi.advanceTimersByTimeAsync(5000);
      expect(exportStatus).toHaveBeenCalledTimes(1);
      expect(c.exportRunning).toBe(false);
      expect(toastStore.error).toHaveBeenCalledWith('Export failed: x');
      c.dispose();
    } finally {
      vi.useRealTimers();
    }
  });

  it('a refused request toasts the served detail and stops running', async () => {
    vi.mocked(exportYolo).mockRejectedValue(
      new ApiError(422, '/x', { detail: 'nothing to export: empty' }),
    );
    const c = createExportRunController(async () => {});
    await c.runExport();
    expect(toastStore.error).toHaveBeenCalledWith(
      'Export failed: nothing to export: empty',
    );
    expect(c.exportRunning).toBe(false);
  });

  it.each([
    ['a gateway timeout', new ApiError(504, '/export/yolo', '<html>504</html>')],
    ['no answer at all', new TypeError('Failed to fetch')],
  ])('%s is not shown as a failed export', async (_name, refusal) => {
    vi.mocked(exportYolo).mockRejectedValue(refusal);
    const c = createExportRunController(async () => {});
    c.exportState = { status: 'success', last_run: null, export_name: 'older' };
    await c.runExport();
    expect(toastStore.error).not.toHaveBeenCalled();
    expect(toastStore.warn).toHaveBeenCalled();
    expect(c.noAnswer).toContain('may still be working');
    expect(c.noAnswer).toContain('Train page');
    expect(c.exportModalOpen).toBe(true);
    expect(c.exportRunning).toBe(false);
  });

  it('a refused export does not leave the dialog saying the earlier one completed', async () => {
    vi.mocked(exportYolo).mockRejectedValue(
      new ApiError(500, '/export/yolo', { detail: 'export failed' }),
    );
    const c = createExportRunController(async () => {});
    c.exportState = { status: 'success', last_run: null, export_name: 'older' };
    await c.runExport();
    expect(c.exportModalOpen).toBe(false);
    expect(c.noAnswer).toBeNull();
    expect(toastStore.error).toHaveBeenCalledWith('Export failed: export failed');
  });
});

describe('an export that left images out', () => {
  const incompleteResult = {
    status: 'success',
    export_name: 'v2',
    image_count: 5,
    images_not_copied: 3,
    warning: '3 images could not be found or copied and are not in this export.',
  };

  it('is a warning with the number, not "complete", though the status shows the current one', async () => {
    vi.mocked(exportYolo).mockResolvedValue(incompleteResult as never);
    const c = createExportRunController(async () => {
      c.exportState = { status: 'success', last_run: null, export_name: 'v1' };
    });
    await c.runExport();
    expect(c.incomplete).toEqual({
      exportName: 'v2',
      warning: incompleteResult.warning,
    });
    expect(toastStore.success).not.toHaveBeenCalled();
    expect(toastStore.warn).toHaveBeenCalledWith(incompleteResult.warning);

    vi.mocked(exportYolo).mockResolvedValue({
      status: 'success',
      images_not_copied: 0,
      warning: null,
    } as never);
    await c.runExport();
    expect(c.incomplete).toBeNull();
    c.dispose();
  });
});
