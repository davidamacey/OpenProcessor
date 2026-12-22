import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import { setScopedPrefix } from '$lib/api';
import { ApiError } from '$lib/api_errors';
import { mountUi } from '$lib/test/mountUi';
import ZipExportDialog from './ZipExportDialog.svelte';

const getZipEstimate = vi.fn();
const postZipExport = vi.fn();
const getZipExport = vi.fn();
vi.mock('$lib/api_libraryTidy', () => ({
  getZipEstimate: (...a: unknown[]) => getZipEstimate(...a),
  postZipExport: (...a: unknown[]) => postZipExport(...a),
  getZipExport: (...a: unknown[]) => getZipExport(...a),
}));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const parts = [{ image_ids: ['a', 'b'], filter: null, buckets: null }];

beforeEach(() => {
  getZipEstimate.mockReset();
  postZipExport.mockReset();
  getZipExport.mockReset();
  sessionStorage.clear();
  document.body.innerHTML = '';
  setScopedPrefix('/curation/projects/holiday');
});

describe('ZipExportDialog', () => {
  it('starts with the first allowed choice and sends the chosen words once', async () => {
    getZipEstimate.mockResolvedValue({
      choices: [
        {
          value: 'keep',
          label: 'Keep the place',
          help: 'k',
          allowed: false,
          reason: 'No.',
        },
        {
          value: 'coarse',
          label: 'Blur the place',
          help: 'c',
          allowed: true,
          reason: null,
        },
        {
          value: 'drop',
          label: 'Remove the place',
          help: 'd',
          allowed: true,
          reason: null,
        },
      ],
      n_photos: 2,
      n_photos_capped: false,
      size_bytes: 10,
      refusal: null,
      sentence: 'The zip will hold 2 photos.',
    });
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
      'Keep the place',
      'Blur the place',
      'Remove the place',
    ]);
    expect((radios[0] as HTMLButtonElement).disabled).toBe(true);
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
      parts,
      location: 'coarse',
      sidecars: true,
      embed_tags: true,
      raw_sidecars: true,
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
    getZipEstimate.mockResolvedValue({
      choices: [
        {
          value: 'keep',
          label: 'Keep the place',
          help: 'k',
          allowed: false,
          reason: 'No.',
        },
        {
          value: 'coarse',
          label: 'Blur the place',
          help: 'c',
          allowed: true,
          reason: null,
        },
        {
          value: 'drop',
          label: 'Remove the place',
          help: 'd',
          allowed: true,
          reason: null,
        },
      ],
      n_photos: 2,
      n_photos_capped: false,
      size_bytes: 10,
      refusal: null,
      sentence: 'The zip will hold 2 photos.',
    });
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

  it('does not start while the server refuses the size', async () => {
    getZipEstimate.mockResolvedValue({
      choices: [
        {
          value: 'drop',
          label: 'Remove the place',
          help: 'd',
          allowed: true,
          reason: null,
        },
      ],
      n_photos: 20001,
      n_photos_capped: true,
      size_bytes: 0,
      refusal: 'That is more than 20,000 photos.',
      sentence: 'That is more than 20,000 photos.',
    });
    mountUi(ZipExportDialog, { parts, onclose: vi.fn() });
    await settle();
    expect(
      document.body.querySelector('[data-testid="zip-estimate"]')!.textContent,
    ).toContain('more than 20,000 photos');
    expect(
      document.body.querySelector<HTMLButtonElement>('[data-testid="zip-start"]')!
        .disabled,
    ).toBe(true);
  });

  it('sends both tag options on by default and turns them off, with the reason, for the strip choice', async () => {
    const choice = (value: string, label: string) => ({
      value,
      label,
      help: value,
      allowed: true,
      reason: null,
    });
    getZipEstimate.mockResolvedValue({
      choices: [choice('keep', 'Keep the place'), choice('strip', 'Only the picture')],
      n_photos: 2,
      n_photos_capped: false,
      size_bytes: 10,
      refusal: null,
      sentence: 'The zip will hold 2 photos.',
    });
    postZipExport.mockReturnValue(new Promise(() => {}));
    mountUi(ZipExportDialog, { parts, onclose: vi.fn() });
    await settle();
    const embed = document.body.querySelector<HTMLInputElement>(
      '[data-testid="zip-embed-tags"]',
    )!;
    const raw = document.body.querySelector<HTMLInputElement>(
      '[data-testid="zip-raw-sidecars"]',
    )!;
    expect([embed.checked, embed.disabled, raw.checked, raw.disabled]).toEqual([
      true,
      false,
      true,
      false,
    ]);
    embed.click();
    flushSync();
    const radios = [...document.body.querySelectorAll<HTMLButtonElement>('[role=radio]')];
    radios[1]!.click();
    flushSync();
    expect(embed.disabled).toBe(true);
    expect(raw.disabled).toBe(true);
    expect(
      document.body.querySelector('[data-testid="zip-embed-help"]')!.textContent,
    ).toContain('writes no tag');
    document.body.querySelector<HTMLButtonElement>('[data-testid="zip-start"]')!.click();
    flushSync();
    expect(postZipExport).toHaveBeenCalledWith({
      parts,
      location: 'strip',
      sidecars: false,
      embed_tags: false,
      raw_sidecars: true,
    });
  });

  const q = (id: string) => document.body.querySelector(`[data-testid="${id}"]`);
  async function makeZip() {
    getZipEstimate.mockResolvedValue({
      choices: [
        { value: 'drop', label: 'Remove', help: 'd', allowed: true, reason: null },
      ],
      n_photos: 2,
      n_photos_capped: false,
      size_bytes: 10,
      refusal: null,
      sentence: 'The zip will hold 2 photos.',
    });
    postZipExport.mockResolvedValue({ id: 'e1' });
    getZipExport.mockResolvedValue({
      export_id: 'e1',
      state: 'completed',
      state_label: 'Ready',
      n_photos: 2,
      progress_photos: 2,
      size_bytes: 10,
      expires_at: null,
      file_url: '/curation/projects/holiday/library/exports/e1/file',
      sentence: 'Kept for 72 hours.',
    });
    const shown = mount(ZipExportDialog, {
      target: document.body,
      props: { parts, onclose: vi.fn() },
    });
    flushSync();
    await settle();
    (q('zip-start') as HTMLButtonElement).click();
    await settle();
    await settle();
    void unmount(shown);
  }

  it('closed and opened again on the same photos, it shows the same zip', async () => {
    await makeZip();
    mountUi(ZipExportDialog, { parts, onclose: vi.fn() });
    await settle();
    expect(q('zip-download')).not.toBeNull();
    expect(q('zip-start')).toBeNull();
    expect(postZipExport).toHaveBeenCalledTimes(1);
    (q('zip-again') as HTMLButtonElement).click();
    await settle();
    expect(q('zip-start')).not.toBeNull();
  });

  it('keeps the last zip reachable when other photos are chosen', async () => {
    await makeZip();
    mountUi(ZipExportDialog, {
      parts: [{ image_ids: ['c'], filter: null, buckets: null }],
      onclose: vi.fn(),
    });
    await settle();
    await settle();
    expect(q('zip-start')).not.toBeNull();
    expect(
      q('zip-earlier')!.querySelector('[data-testid="zip-download"]'),
    ).not.toBeNull();
  });

  it('forgets a zip the server no longer has', async () => {
    await makeZip();
    getZipExport.mockRejectedValue(new ApiError(404, '/x', {}));
    mountUi(ZipExportDialog, { parts, onclose: vi.fn() });
    for (let i = 0; i < 4; i++) await settle();
    await new Promise((r) => setTimeout(r, 1500));
    await settle();
    expect(q('zip-start')).not.toBeNull();
    expect(q('zip-earlier')).toBeNull();
  });
});
