import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import GpxUploadDialog from './GpxUploadDialog.svelte';
import { toastStore } from '$stores/toast.svelte';

const uploadGpx = vi.fn();
vi.mock('$lib/api_libraryMetadata', () => ({
  getTracks: vi.fn().mockResolvedValue({ tracks: [] }),
  uploadGpx: (...a: unknown[]) => uploadGpx(...a),
  postGeotag: vi.fn(),
}));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};

beforeEach(() => uploadGpx.mockReset());

describe('GpxUploadDialog file field', () => {
  it('uses the kit file picker: a labelled Upload GPX files button over a hidden multiple input with its accept', async () => {
    mountUi(GpxUploadDialog, { mediaIds: ['p1'], onclose: vi.fn(), onchanged: vi.fn() });
    await settle();
    const input = document.querySelector<HTMLInputElement>(
      '[data-testid="gpx-file-input"]',
    )!;
    expect(input.getAttribute('accept')).toBe('.gpx,application/gpx+xml');
    expect(input.multiple).toBe(true);
    expect(input.classList).toContain('sr-only');
    expect(document.querySelector(`label[for="${input.id}"]`)!.textContent!.trim()).toBe(
      'Upload GPX files',
    );
  });

  it('uploads the chosen files, then forgets them so the same file can be chosen again', async () => {
    uploadGpx.mockResolvedValue({ tracks: [], files: [] });
    mountUi(GpxUploadDialog, { mediaIds: ['p1'], onclose: vi.fn(), onchanged: vi.fn() });
    await settle();
    const input = document.querySelector<HTMLInputElement>(
      '[data-testid="gpx-file-input"]',
    )!;
    const file = new File(['<gpx/>'], 'walk.gpx');
    Object.defineProperty(input, 'files', { value: [file], configurable: true });
    input.dispatchEvent(new Event('change', { bubbles: true }));
    await settle();
    expect(uploadGpx).toHaveBeenCalledWith([file]);
    expect(document.querySelector('[data-testid="file-picker-name"]')!.textContent).toBe(
      'No file chosen',
    );
  });

  it('names each refused file with the served sentence and still reports the files that were added', async () => {
    const error = vi.spyOn(toastStore, 'error');
    const success = vi.spyOn(toastStore, 'success');
    uploadGpx.mockResolvedValue({
      tracks: [{ track_id: 't1' }],
      files: [
        {
          file_name: 'ok.gpx',
          accepted: true,
          track_ids: ['t1'],
          code: null,
          sentence: null,
        },
        {
          file_name: 'bad.gpx',
          accepted: false,
          track_ids: [],
          code: 'not_gpx',
          sentence: 'not a GPX file: no element found',
        },
      ],
    });
    mountUi(GpxUploadDialog, { mediaIds: ['p1'], onclose: vi.fn(), onchanged: vi.fn() });
    await settle();
    const input = document.querySelector<HTMLInputElement>(
      '[data-testid="gpx-file-input"]',
    )!;
    Object.defineProperty(input, 'files', {
      value: [new File(['<gpx/>'], 'ok.gpx'), new File(['x'], 'bad.gpx')],
      configurable: true,
    });
    input.dispatchEvent(new Event('change', { bubbles: true }));
    await settle();
    expect(success).toHaveBeenCalledWith('1 track added');
    expect(error).toHaveBeenCalledWith('bad.gpx: not a GPX file: no element found');
  });
});
