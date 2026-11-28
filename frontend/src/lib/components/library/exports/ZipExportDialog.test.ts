import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { setScopedPrefix } from '$lib/api';
import { mountUi } from '$lib/test/mountUi';
import ZipExportDialog from './ZipExportDialog.svelte';

const getLocationPolicy = vi.fn();
const postZipExport = vi.fn();
const getZipExport = vi.fn();
vi.mock('$lib/api_libraryTidy', () => ({
  getLocationPolicy: (...a: unknown[]) => getLocationPolicy(...a),
  postZipExport: (...a: unknown[]) => postZipExport(...a),
  getZipExport: (...a: unknown[]) => getZipExport(...a),
}));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const parts = [{ image_ids: ['a', 'b'], filter: null, buckets: null }];

beforeEach(() => {
  getLocationPolicy.mockReset();
  postZipExport.mockReset();
  getZipExport.mockReset();
  setScopedPrefix('/curation/projects/holiday');
});

describe('ZipExportDialog', () => {
  it('starts with the first allowed choice and sends the chosen words once', async () => {
    getLocationPolicy.mockResolvedValue({ location_policy: 'store_coarse', revision: 1 });
    let release: (v: unknown) => void = () => {};
    postZipExport.mockReturnValue(new Promise((r) => (release = r)));
    getZipExport.mockResolvedValue({
      export_id: 'e1',
      state: 'completed',
      state_label: 'Ready',
      n_photos: 2,
      progress_photos: 2,
      location: 'coarse',
      sidecars: true,
      size_bytes: 10,
      created_at: '2026-11-27T10:00:00Z',
      expires_at: null,
      file_url: '/curation/projects/holiday/library/exports/e1/file',
      sentence: 'Kept for 72 hours.',
    });
    mountUi(ZipExportDialog, { parts, onclose: vi.fn() });
    await settle();
    const radios = [...document.body.querySelectorAll('[role=radio]')];
    expect(radios.map((r) => r.textContent!.trim())).toEqual([
      'Blur the place',
      'Remove the place',
    ]);
    document.body
      .querySelector<HTMLInputElement>('[data-testid="zip-sidecars"]')!
      .click();
    const start = document.body.querySelector<HTMLButtonElement>(
      '[data-testid="zip-start"]',
    )!;
    start.click();
    start.click();
    flushSync();
    expect(postZipExport).toHaveBeenCalledTimes(1);
    expect(postZipExport).toHaveBeenCalledWith({
      selection: parts[0],
      location: 'coarse',
      sidecars: true,
    });
    release({
      kind: 'library_zip',
      kind_label: 'Zip',
      id: 'e1',
      label: 'Zip',
      started_at: null,
    });
    await settle();
    await settle();
    expect(document.body.querySelector('[data-testid="zip-download"]')).not.toBeNull();
  });

  it('shows the served refusal and lets the person try again', async () => {
    getLocationPolicy.mockResolvedValue({ location_policy: 'store', revision: 1 });
    postZipExport.mockRejectedValue(new Error('A zip holds at most 20,000 photos.'));
    mountUi(ZipExportDialog, { parts, onclose: vi.fn() });
    await settle();
    const start = document.body.querySelector<HTMLButtonElement>(
      '[data-testid="zip-start"]',
    )!;
    start.click();
    await settle();
    expect(document.body.querySelector('[data-testid="zip-error"]')!.textContent).toBe(
      'A zip holds at most 20,000 photos.',
    );
    expect(start.disabled).toBe(false);
  });
});
