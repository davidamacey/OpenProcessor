import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api_errors';
import { shareZip } from '$lib/test/fixtures/sharingLink';
import { mountUi } from '$lib/test/mountUi';

const api = vi.hoisted(() => ({ startLinkZip: vi.fn(), getLinkZip: vi.fn() }));
vi.mock('$lib/api_sharing', () => api);

import ZipButton from './ZipButton.svelte';

const q = (el: HTMLElement, id: string) =>
  el.querySelector<HTMLElement>(`[data-testid="${id}"]`);

describe('ZipButton', () => {
  it('starts the zip, follows its served state and offers the served file when it is ready', async () => {
    api.startLinkZip.mockResolvedValue({ id: 'z1', kind: 'share_zip' });
    api.getLinkZip.mockResolvedValueOnce(shareZip()).mockResolvedValue(
      shareZip({
        state: 'completed',
        state_label: 'Ready',
        progress_photos: 2,
        size_bytes: 504_000_000,
        file_url: '/curation/s/l1/zip/z1/file',
        sentence: 'The file is kept for 24 hours.',
      }),
    );
    const el = mountUi(ZipButton, { linkId: 'l1' });
    q(el, 'zip-start')!.click();
    await vi.waitFor(() =>
      expect(q(el, 'zip-status')!.textContent).toContain('Making the zip'),
    );
    expect(api.getLinkZip).toHaveBeenCalledWith('l1', 'z1', expect.anything());
    await vi.waitFor(() => expect(q(el, 'zip-download')).not.toBeNull());
    expect(q(el, 'zip-download')!.getAttribute('href')).toBe(
      '/curation/s/l1/zip/z1/file',
    );
    expect(q(el, 'zip-status')!.textContent).toContain('The file is kept for 24 hours.');
  });

  it('shows the served refusal of a zip that cannot start', async () => {
    api.startLinkZip.mockRejectedValue(
      new ApiError(429, '/x', { detail: 'You have made enough zips today.' }),
    );
    const el = mountUi(ZipButton, { linkId: 'l1' });
    q(el, 'zip-start')!.click();
    await vi.waitFor(() => expect(q(el, 'zip-failed')).not.toBeNull());
    expect(q(el, 'zip-failed')!.textContent).toBe('You have made enough zips today.');
  });
});
