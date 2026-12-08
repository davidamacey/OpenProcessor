import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { ApiError } from '$lib/api_errors';
import { mountUi } from '$lib/test/mountUi';

const api = vi.hoisted(() => ({ page: vi.fn(), status: vi.fn() }));
vi.mock('$lib/api_libraryThings', () => ({
  getThings: api.page,
  getThingsStatus: api.status,
}));
import EncoderMismatchNotice from './EncoderMismatchNotice.svelte';
import ThingsScreen from '../things/ThingsScreen.svelte';

const settle = async () => {
  await new Promise((r) => setTimeout(r, 20));
  flushSync();
};
const q = (root: HTMLElement, id: string) => root.querySelector(`[data-testid="${id}"]`);
const mismatch = () =>
  new ApiError(409, '/x', {
    detail: { error: 'encoder_mismatch', message: 'Finish the switch first.' },
  });

beforeEach(() => {
  api.page.mockReset();
  api.status.mockReset();
});

describe('EncoderMismatchNotice', () => {
  it('shows the served message and a link to the library settings', () => {
    const root = mountUi(EncoderMismatchNotice, { title: 'T', message: 'Served.' });
    expect(q(root, 'error-state-message')?.textContent).toBe('Served.');
    expect(q(root, 'encoder-mismatch-link')?.getAttribute('href')).toContain(
      '/library/settings',
    );
  });
});

describe('Things on a mismatched encoder', () => {
  it('shows the notice when the page of things answers encoder_mismatch', async () => {
    api.status.mockResolvedValue({ state: 'on', reason: '' });
    api.page.mockRejectedValue(mismatch());
    const root = mountUi(ThingsScreen);
    await settle();
    expect(q(root, 'encoder-mismatch')).not.toBeNull();
    expect(q(root, 'error-state-message')?.textContent).toBe('Finish the switch first.');
  });

  it('keeps the plain error for another failure', async () => {
    api.status.mockResolvedValue({ state: 'on', reason: '' });
    api.page.mockRejectedValue(new Error('down'));
    const root = mountUi(ThingsScreen);
    await settle();
    expect(q(root, 'encoder-mismatch')).toBeNull();
    expect(q(root, 'error-state')).not.toBeNull();
  });
});
