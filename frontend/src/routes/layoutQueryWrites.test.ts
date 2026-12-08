/**
 * A load that reads `url` outside `untrack` runs again on every URL write, a query-only one
 * included. The workspace writes its state (view, queue, focus, filter) to the query on every
 * step, so the root and project layouts must read the path only inside `untrack`: otherwise each
 * step re-reads the session, the region profile and the keymap, and a busy API makes the page
 * look hung.
 */
import { describe, expect, it, vi } from 'vitest';
import { API_PREFIX } from '$lib/api';
import { projectsStore } from '$stores/projects.svelte';
import { testProject } from '$lib/test/fixtures/projects';

vi.mock('$lib/api_account', () => ({
  getSession: vi.fn(async () => ({ user: { display_name: 'Sam' } })),
}));
vi.mock('$lib/annotations/deploymentProfiles', () => ({
  loadDeploymentProfiles: vi.fn(async () => undefined),
}));
vi.mock('$stores/regionProfile.svelte', () => ({ loadRegionProfile: vi.fn() }));
vi.mock('$stores/keymap.svelte', () => ({ loadKeymap: vi.fn() }));

import { load as rootLoad } from './+layout';
import { load as projectLoad } from './p/[project]/+layout';

/** An event whose `url` records every read made outside `untrack`. */
function watched(path: string) {
  const tracked: string[] = [];
  let untracking = false;
  const real = new URL(`http://x${path}`);
  const url = new Proxy(real, {
    get(target, key) {
      if (!untracking) tracked.push(String(key));
      const value = Reflect.get(target, key) as unknown;
      return typeof value === 'function' ? value.bind(target) : value;
    },
  });
  const untrack = <T>(fn: () => T): T => {
    untracking = true;
    try {
      return fn();
    } finally {
      untracking = false;
    }
  };
  return { event: { url, route: { id: '/p/[project]/workspace' }, untrack }, tracked };
}

describe('layout loads and the query', () => {
  it('the root load tracks the route, not the URL', async () => {
    vi.spyOn(projectsStore, 'load').mockResolvedValue(undefined as never);
    const { event, tracked } = watched('/p/default/workspace?view=review');
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    await rootLoad(event as any);
    expect(tracked).toEqual([]);
  });

  it('the project load tracks the route and the project, not the URL', async () => {
    const project = testProject({ slug: 'default', prefix: API_PREFIX });
    projectsStore.list = [project];
    const { event, tracked } = watched('/p/default/workspace?view=review');
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    await (projectLoad as any)({
      ...event,
      params: { project: 'default' },
      parent: async () => ({ apiBase: '', projectsError: null }),
    });
    expect(tracked).toEqual([]);
  });
});
