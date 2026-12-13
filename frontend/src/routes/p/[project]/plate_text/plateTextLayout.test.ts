/**
 * The Plate text tabs: while text is not stored, Groups and Search are disabled and only
 * Privacy stays open.
 */
import { flushSync } from 'svelte';
import { describe, expect, it, vi } from 'vitest';
import { mountUi, snip } from '$lib/test/mountUi';

const api = vi.hoisted(() => ({ getPrivacy: vi.fn(), putPrivacy: vi.fn() }));
vi.mock('$lib/api_privacy', () => api);
vi.mock('$app/state', () => ({
  page: { url: new URL('http://x/p/default/plate_text') },
}));

import Layout from './+layout.svelte';

const privacy = (effective_mode: string) => ({
  plate_mode: effective_mode,
  ceiling: 'raw',
  effective_mode,
  modes_offered: ['off', 'raw'],
  raw_retention_days: null,
  faces: { in_app: 'show', shares: 'show', exports: 'show' },
  plates: { in_app: 'show', shares: 'show', exports: 'show' },
  faces_enabled: null,
  outbound_covers: false,
  revision: 1,
  purge_job_id: null,
});

async function tabs(mode: string): Promise<Record<string, string | null>> {
  api.getPrivacy.mockResolvedValue(privacy(mode));
  const el = mountUi(Layout, { children: snip('<p>body</p>') });
  await vi.waitFor(() => expect(api.getPrivacy).toHaveBeenCalled());
  await new Promise((r) => setTimeout(r));
  flushSync();
  return Object.fromEntries(
    [...el.querySelectorAll('nav a, [role="tab"]')].map((a) => [
      a.textContent!.trim(),
      a.getAttribute('aria-disabled'),
    ]),
  );
}

describe('Plate text tabs', () => {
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
