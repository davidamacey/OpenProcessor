import { beforeEach, describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';

const api = vi.hoisted(() => ({ getUsage: vi.fn() }));
vi.mock('$lib/api_account', async (orig) => ({
  ...(await orig<typeof import('$lib/api_account')>()),
  ...api,
}));

import UsageMeter from './UsageMeter.svelte';

const usage = (over: Record<string, unknown> = {}) => ({
  used_bytes: 48_000_000_000,
  quota_bytes: 200_000_000_000,
  bytes_left: 152_000_000_000,
  fraction: 0.24,
  sentence: 'You have used 48 GB of your 200 GB.',
  ...over,
});
const q = (el: ParentNode, id: string) =>
  el.querySelector<HTMLElement>(`[data-testid="${id}"]`);

describe('UsageMeter', () => {
  beforeEach(() => {
    api.getUsage.mockReset();
  });

  it('shows the served sentence and a bar at the served fraction', async () => {
    api.getUsage.mockResolvedValue(usage());
    const el = mountUi(UsageMeter);
    await vi.waitFor(() => expect(q(el, 'usage-sentence')).not.toBeNull());
    expect(q(el, 'usage-sentence')!.textContent!.trim()).toBe(
      'You have used 48 GB of your 200 GB.',
    );
    const bar = el.querySelector('[role="meter"]')!;
    expect(bar.getAttribute('aria-valuenow')).toBe('24');
    expect(bar.getAttribute('aria-labelledby')).toBe(q(el, 'usage-sentence')!.id);
  });

  it('without a limit it shows the sentence and no bar', async () => {
    api.getUsage.mockResolvedValue(
      usage({
        quota_bytes: null,
        bytes_left: null,
        fraction: null,
        sentence: 'You have used 48 GB.',
      }),
    );
    const el = mountUi(UsageMeter);
    await vi.waitFor(() => expect(q(el, 'usage-sentence')).not.toBeNull());
    expect(el.querySelector('[role="meter"]')).toBeNull();
  });

  it('a full quota reads as full and never wider than the bar', async () => {
    api.getUsage.mockResolvedValue(
      usage({ fraction: 1.3, sentence: 'You are over your limit.' }),
    );
    const el = mountUi(UsageMeter);
    await vi.waitFor(() => expect(el.querySelector('[role="meter"]')).not.toBeNull());
    expect(el.querySelector('[role="meter"]')!.getAttribute('aria-valuenow')).toBe('100');
  });

  it('shows nothing when the server cannot say', async () => {
    api.getUsage.mockRejectedValue(new Error('down'));
    const el = mountUi(UsageMeter);
    await vi.waitFor(() => expect(api.getUsage).toHaveBeenCalled());
    expect(q(el, 'usage-meter')).toBeNull();
  });
});
