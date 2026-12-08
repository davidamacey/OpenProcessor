import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import { aboutStore } from '$stores/about.svelte';
import type { AboutInfo } from '$contracts/ts/libraryWire';

const api = vi.hoisted(() => ({ getAbout: vi.fn() }));
vi.mock('$lib/api_about', async (orig) => ({
  ...(await orig<typeof import('$lib/api_about')>()),
  ...api,
}));

import AboutModal from './AboutModal.svelte';

const info: AboutInfo = {
  product: 'OpenProcessor',
  release_version: '0.7.0-w32c',
  commit: '0123456',
  build_date: '2026-12-05T10:00:00Z',
  api_version: 'v1',
  license_id: 'AGPL-3.0-or-later',
  license_name: 'GNU Affero General Public License v3.0 or later',
  copyright: 'Copyright (c) OpenProcessor Contributors',
  source_url: 'https://example.test/source',
  docs_url: 'https://example.test/docs',
  license_path: '/curation/about/license',
  notices_path: '/curation/about/notices',
  features: [{ key: 'faces', label: 'Face recognition', on: false }],
};

async function render(open: boolean): Promise<HTMLElement> {
  const target = mountUi(AboutModal, { open, onclose: vi.fn(), appName: 'Cropwright' });
  await vi.waitFor(() => expect(aboutStore.info !== null || !open).toBe(true));
  flushSync();
  return target;
}

beforeEach(() => {
  aboutStore.reset();
  api.getAbout.mockResolvedValue(info);
});
afterEach(() => vi.restoreAllMocks());

describe('AboutModal', () => {
  it('describes both parts of the app', async () => {
    const text = (await render(true)).textContent ?? '';
    expect(text).toContain('Library');
    expect(text).toContain('Projects workspace');
  });

  it('shows the served release, commit, API version and license', async () => {
    const root = await render(true);
    expect(root.querySelector('[data-testid=about-release]')?.textContent).toBe(
      '0.7.0-w32c',
    );
    expect(root.querySelector('[data-testid=about-commit]')?.textContent).toBe('0123456');
    expect(root.querySelector('[data-testid=about-api]')?.textContent).toBe('v1');
    const text = root.textContent ?? '';
    expect(text).toContain('AGPL-3.0-or-later');
    expect(text).not.toMatch(/\bMIT\b/);
    expect(root.querySelector('[data-testid=about-copyright]')?.textContent).toBe(
      'Copyright (c) OpenProcessor Contributors',
    );
  });

  it('links the source, the license text, the docs and the third-party notices', async () => {
    const root = await render(true);
    const href = (id: string) =>
      root.querySelector<HTMLAnchorElement>(`[data-testid=${id}]`)?.getAttribute('href');
    expect(href('about-source')).toBe('https://example.test/source');
    expect(href('about-docs')).toBe('https://example.test/docs');
    expect(href('about-license')).toBe('/curation/about/license');
    expect(href('about-notices')).toBe('/curation/about/notices');
  });

  it('copies a summary made from the served facts', async () => {
    const write = vi.fn().mockResolvedValue(undefined);
    vi.stubGlobal('navigator', { clipboard: { writeText: write } });
    const root = await render(true);
    root.querySelector<HTMLButtonElement>('[data-testid=about-copy]')!.click();
    await vi.waitFor(() => expect(write).toHaveBeenCalledOnce());
    const text = write.mock.calls[0]![0] as string;
    expect(text).toContain('OpenProcessor 0.7.0-w32c');
    expect(text).toContain('Commit: 0123456');
    expect(text).toContain('Face recognition: off');
    expect(text).toContain('Source: https://example.test/source');
    vi.unstubAllGlobals();
  });

  it('says so when the facts did not load, and does not invent a version', async () => {
    api.getAbout.mockRejectedValue(new Error('down'));
    const target = mountUi(AboutModal, {
      open: true,
      onclose: vi.fn(),
      appName: 'Cropwright',
    });
    await vi.waitFor(() => expect(aboutStore.error).not.toBeNull());
    flushSync();
    expect(target.textContent).toContain('The version details did not load');
    expect(target.querySelector('[data-testid=about-release]')).toBeNull();
  });

  it('renders nothing while closed', async () => {
    expect((await render(false)).textContent).not.toContain('Projects workspace');
  });
});
