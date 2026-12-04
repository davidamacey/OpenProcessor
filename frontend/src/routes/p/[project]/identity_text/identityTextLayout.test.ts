/**
 * The Text on objects tabs: while text is not stored, Groups and Search are disabled and only
 * Privacy stays open.
 */
import { flushSync } from 'svelte';
import { describe, expect, it, vi } from 'vitest';
import { mountUi, snip } from '$lib/test/mountUi';

const api = vi.hoisted(() => ({
  getIdentityTextPolicy: vi.fn(),
  putIdentityTextPolicy: vi.fn(),
}));
vi.mock('$lib/api_identityText', () => api);
vi.mock('$app/state', () => ({
  page: { url: new URL('http://x/p/default/identity_text') },
}));

import Layout from './+layout.svelte';

const policy = (effective_mode: string) => ({
  mode: effective_mode,
  ceiling: 'raw',
  effective_mode,
  modes_offered: ['off', 'raw'],
  raw_retention_days: null,
  revision: 1,
});

async function tabs(mode: string): Promise<Record<string, string | null>> {
  api.getIdentityTextPolicy.mockResolvedValue(policy(mode));
  const el = mountUi(Layout, { children: snip('<p>body</p>') });
  await vi.waitFor(() => expect(api.getIdentityTextPolicy).toHaveBeenCalled());
  await new Promise((r) => setTimeout(r));
  flushSync();
  return Object.fromEntries(
    [...el.querySelectorAll('nav a, [role="tab"]')].map((a) => [
      a.textContent!.trim(),
      a.getAttribute('aria-disabled'),
    ]),
  );
}

describe('Text on objects tabs', () => {
  it('disables Groups and Search while text is not stored', async () => {
    expect(await tabs('off')).toEqual({
      Groups: 'true',
      Search: 'true',
      Privacy: null,
    });
  });

  it('keeps every tab open while text is stored', async () => {
    expect(await tabs('raw')).toEqual({ Groups: null, Search: null, Privacy: null });
  });
});
