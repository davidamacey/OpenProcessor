import { describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import SetupLinkShown from './SetupLinkShown.svelte';

const q = (id: string) =>
  document.body.querySelector<HTMLElement>(`[data-testid="${id}"]`);

describe('SetupLinkShown', () => {
  it('shows the link, the day it ends and the served warning', () => {
    mountUi(SetupLinkShown, {
      person: 'Ben',
      link: 'https://photos.example.test:5184/setup/abc123',
      expiresAt: '2026-12-04T09:30:00Z',
      warning: 'Copy this link now. It is shown once.',
      onclose: vi.fn(),
    });
    expect(q('setup-link')!.textContent!.trim()).toBe(
      'https://photos.example.test:5184/setup/abc123',
    );
    expect(q('setup-link-warning')!.textContent).toContain('It is shown once.');
    expect(q('setup-link-expires')!.textContent).toContain('2026');
  });

  it('Copy puts the link on the clipboard', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, 'clipboard', {
      value: { writeText },
      configurable: true,
    });
    mountUi(SetupLinkShown, {
      person: 'Ben',
      link: 'https://photos.example.test:5184/setup/abc123',
      expiresAt: '2026-12-04T09:30:00Z',
      warning: 'w',
      onclose: vi.fn(),
    });
    q('setup-link-copy')!.click();
    await vi.waitFor(() =>
      expect(writeText).toHaveBeenCalledWith(
        'https://photos.example.test:5184/setup/abc123',
      ),
    );
  });
});
