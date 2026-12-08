/**
 * The maintenance screen is mounted once, in the root layout, so it covers every route; the
 * layout keeps every child it rendered before.
 */
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { flushSync } from 'svelte';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { OPEN_SERVER } from '$lib/test/fixtures/backup';
import { mountUi, snip } from '$lib/test/mountUi';
import { maintenance } from '$stores/maintenance.svelte';

vi.mock('$app/state', () => ({
  page: { url: new URL('http://x/p/default/library/backup'), route: { id: null } },
  updated: { current: false },
  navigating: { to: null },
}));
vi.mock('$app/navigation', () => ({ afterNavigate: vi.fn(), beforeNavigate: vi.fn() }));
vi.mock('$lib/sse', () => ({
  subscribeGlobalEvents: vi.fn(() => ({ close: vi.fn() })),
}));

import Layout from './+layout.svelte';

const layout = readFileSync(
  path.join(path.dirname(fileURLToPath(import.meta.url)), '+layout.svelte'),
  'utf-8',
);

describe('the root layout', () => {
  it('mounts the maintenance screen once, outside the project-list error branch', () => {
    expect(layout).toContain(
      "import MaintenanceScreen from '$lib/components/backup/MaintenanceScreen.svelte';",
    );
    expect(layout.match(/<MaintenanceScreen \/>/g)).toHaveLength(1);
    expect(layout.slice(layout.lastIndexOf('{/if}'))).toContain('<MaintenanceScreen />');
  });

  it('keeps the page, the new-version notice and the toasts', () => {
    expect(layout).toContain('{@render children?.()}');
    expect(layout).toContain('data-testid="new-version-banner"');
    expect(layout).toContain('<Toast />');
    expect(layout).toContain('data-testid="projects-blocking-error"');
  });
});

// jsdom does not reflect the `inert` property to an attribute, a browser does: accept both.
const underInert = (node: Element | null): boolean => {
  for (let el = node; el; el = el.parentElement) {
    if ((el as HTMLElement).inert || el.hasAttribute('inert')) return true;
  }
  return false;
};

describe('the page behind the maintenance screen', () => {
  afterEach(() => maintenance.reset());
  const mountLayout = () =>
    mountUi(Layout, {
      children: snip('<button data-testid="page-retry">Retry</button>'),
      data: { apiBase: '', session: { user: {} }, projectsError: null },
    });
  const OFFLINE = {
    ...OPEN_SERVER,
    level: 'offline' as const,
    label: 'Putting your library back',
    message: 'Please wait.',
  };

  it('is inert while the server is offline, so its controls leave the keyboard and the reading order', () => {
    maintenance.accept(OFFLINE);
    const el = mountLayout();
    flushSync();
    expect(underInert(el.querySelector('[data-testid="page-retry"]'))).toBe(true);
    expect(underInert(el.querySelector('[data-testid="maintenance-screen"]'))).toBe(
      false,
    );
  });

  it('is live again when the server is open, and while it only refuses writes', () => {
    maintenance.accept({ ...OFFLINE, level: 'read_only' });
    const el = mountLayout();
    flushSync();
    expect(underInert(el.querySelector('[data-testid="page-retry"]'))).toBe(false);
    maintenance.accept(OPEN_SERVER);
    flushSync();
    expect(underInert(el.querySelector('[data-testid="page-retry"]'))).toBe(false);
  });
});
