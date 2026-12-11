/**
 * ClusterScope mounted against the real workspace controller and stubbed routes: the open
 * cluster is read from the URL's scope, the screen draws, and the "clusters" stage-off banner
 * shows the server's own sentence when the choice has clusters off.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';

vi.mock('$app/state', async () => await import('$lib/test/pageState.svelte'));
vi.mock('$app/navigation', () => ({ goto: vi.fn() }));
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));
vi.mock('$lib/projectPaths', async (orig) => ({
  ...(await orig<typeof import('$lib/projectPaths')>()),
  projectHref: (p: string) => `/p/default${p}`,
}));

import ClusterScope from './ClusterScope.svelte';
import { visit } from '$lib/test/pageState.svelte';
import { effect, processingView } from '$lib/test/fixtures/processing';
import {
  createWorkspaceController,
  type WorkspaceController,
} from '$lib/workspace/workspaceController.svelte';

const json = (body: unknown, status = 200): Response =>
  new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json' },
  });

let ws: WorkspaceController;
let target: HTMLDivElement;
let instance: ReturnType<typeof mount> | null = null;
let urls: string[];
let processing: () => Response;

beforeEach(() => {
  urls = [];
  processing = () => json(processingView());
  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: string) => {
      const u = String(url);
      urls.push(u);
      if (u.endsWith('/processing')) return processing();
      return json({ detail: 'not stubbed' }, 404);
    }),
  );
  visit('/p/default/workspace?view=clusters&scope=cluster%3Au1');
  ws = createWorkspaceController();
  flushSync();
  target = document.createElement('div');
  document.body.appendChild(target);
});

afterEach(() => {
  if (instance) unmount(instance);
  instance = null;
  ws.dispose();
  target.remove();
  vi.unstubAllGlobals();
});

const banner = () => target.querySelector('[data-testid="stage-off-banner"]');

describe('ClusterScope', () => {
  it('mounts for the cluster the URL names and asks for that cluster', async () => {
    instance = mount(ClusterScope, { target, props: { ws } });
    await vi.waitFor(() => {
      flushSync();
      expect(urls.some((u) => u.includes('/clusters/u1'))).toBe(true);
    });
    expect(target.querySelector('.flex.h-full')).not.toBeNull();
  });

  it('shows the served sentence when clusters are off for new photos', async () => {
    processing = () =>
      json(
        processingView({
          effects: [
            effect({
              feature: 'clusters',
              label: 'Clusters',
              available: false,
              sentence: 'New objects are not placed in clusters.',
              needs: ['clustering'],
            }),
          ],
        }),
      );
    instance = mount(ClusterScope, { target, props: { ws } });
    await vi.waitFor(() => {
      flushSync();
      expect(banner()).not.toBeNull();
    });
    expect(banner()!.textContent).toContain('New objects are not placed in clusters.');
  });

  it('draws no banner while clusters work', async () => {
    instance = mount(ClusterScope, { target, props: { ws } });
    await vi.waitFor(() =>
      expect(urls.some((u) => u.endsWith('/processing'))).toBe(true),
    );
    await new Promise((r) => setTimeout(r, 20));
    flushSync();
    expect(banner()).toBeNull();
  });
});
