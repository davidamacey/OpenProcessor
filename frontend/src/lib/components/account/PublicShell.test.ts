import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi, snip } from '$lib/test/mountUi';
import { aboutStore } from '$stores/about.svelte';

const api = vi.hoisted(() => ({ getAbout: vi.fn() }));
vi.mock('$lib/api_about', async (orig) => ({
  ...(await orig<typeof import('$lib/api_about')>()),
  ...api,
}));

import PublicShell from './PublicShell.svelte';

describe('PublicShell footer', () => {
  beforeEach(() => aboutStore.reset());

  it('offers the version, the licence and the source to a person who is not signed in', async () => {
    api.getAbout.mockResolvedValue({
      product: 'OpenProcessor',
      release_version: '0.7.0',
      commit: null,
      build_date: null,
      api_version: 'v1',
      license_id: 'AGPL-3.0-or-later',
      license_name: 'GNU Affero General Public License v3.0 or later',
      copyright: 'Copyright (c) OpenProcessor Contributors',
      source_url: 'https://example.test/source',
      docs_url: 'https://example.test/docs',
      license_path: '/curation/about/license',
      notices_path: '/curation/about/notices',
      features: [],
    });
    const el = mountUi(PublicShell, { title: 'Sign in', children: snip('<p>form</p>') });
    await vi.waitFor(() => expect(aboutStore.info).not.toBeNull());
    flushSync();
    const version = el.querySelector('[data-testid=public-version]')?.textContent ?? '';
    expect(version.replace(/\s+/g, ' ').trim()).toBe('OpenProcessor 0.7.0');
    expect(el.querySelector('[data-testid=about-source]')?.getAttribute('href')).toBe(
      'https://example.test/source',
    );
    expect(el.textContent).toContain('AGPL-3.0-or-later');
  });

  it('shows no footer facts when the server does not answer', async () => {
    api.getAbout.mockRejectedValue(new Error('down'));
    const el = mountUi(PublicShell, { title: 'Sign in', children: snip('<p>form</p>') });
    await vi.waitFor(() => expect(aboutStore.error).not.toBeNull());
    flushSync();
    expect(el.querySelector('[data-testid=public-version]')).toBeNull();
    expect(el.querySelector('[data-testid=about-legal]')).toBeNull();
  });
});
