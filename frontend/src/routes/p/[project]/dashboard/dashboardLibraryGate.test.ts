/**
 * The dashboard is a workspace page: its reads (next steps, dataset stats, crops, clusters, data
 * quality, holdout) are refused a library with `409 project_is_library`. The project layout sends a
 * library away from the section, but a switch to a library runs `select()` before the old page is
 * gone, so the page must read nothing once the active project is a library, including the reads
 * that follow an await.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import { API_PREFIX, setScopedPrefix } from '$lib/api';
import { projectsStore } from '$stores/projects.svelte';
import { nextStepsStore } from '$stores/nextSteps.svelte';
import { testProject } from '$lib/test/fixtures/projects';
import Dashboard from './+page.svelte';

vi.mock('$lib/sse', async (importActual) => ({
  ...(await importActual<typeof import('$lib/sse')>()),
  subscribePipelineEvents: () => ({ close: () => {} }),
}));

const WORKSPACE = testProject({ slug: 'alpha' });
const LIBRARY = testProject({ slug: 'holiday', kind: 'library' });
const WORKSPACE_READS =
  /\/(next_steps|stats\/dataset|stats\/classes|crops|clusters\/partitions|test_holdout\/stats|quality\/readiness|detections\/summary)(\?|$)/;

let fetched: string[];
let release: (() => void) | null;

function stubFetch(hold: boolean): void {
  const gate = new Promise<void>((resolve) => (release = resolve));
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL) => {
      fetched.push(String(input));
      if (hold) await gate;
      const url = String(input);
      const served = url.includes('/next_steps')
        ? { steps: [], next: null, workspace_default_view: null }
        : url.includes('/clusters/partitions')
          ? { partitions: [] }
          : url.includes('/crops')
            ? { items: [], next_cursor: null }
            : null;
      // Reads the page's cards make that this test does not serve fail like a down API.
      return new Response(
        JSON.stringify(served ?? { detail: 'not served in this test' }),
        {
          status: served ? 200 : 503,
          headers: { 'content-type': 'application/json' },
        },
      );
    }),
  );
}

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const reads = () => fetched.filter((url) => WORKSPACE_READS.test(url));

beforeEach(() => {
  fetched = [];
  release = null;
  projectsStore.list = [WORKSPACE, LIBRARY];
  nextStepsStore.reset();
});

afterEach(() => {
  vi.unstubAllGlobals();
  projectsStore.select(testProject({ slug: 'default', prefix: API_PREFIX }));
  setScopedPrefix(API_PREFIX);
});

describe('the dashboard of a library', () => {
  it('reads nothing the server refuses a library', async () => {
    stubFetch(false);
    projectsStore.select(LIBRARY);
    mountUi(Dashboard);
    await settle();
    await settle();
    expect(reads()).toEqual([]);
  });

  it('reads nothing once the project switched to a library while its reads were in flight', async () => {
    stubFetch(true);
    projectsStore.select(WORKSPACE);
    mountUi(Dashboard);
    await settle();
    expect(reads().length).toBeGreaterThan(0);
    const before = fetched.length;
    projectsStore.select(LIBRARY);
    release?.();
    await settle();
    await settle();
    expect(fetched.slice(before).filter((url) => WORKSPACE_READS.test(url))).toEqual([]);
  });

  it('reads nothing when its page is gone and the project switched to a library meanwhile', async () => {
    stubFetch(true);
    projectsStore.select(WORKSPACE);
    const target = document.createElement('div');
    document.body.appendChild(target);
    const page = mount(Dashboard, { target });
    flushSync();
    await settle();
    expect(reads().length).toBeGreaterThan(0);
    const before = fetched.length;
    unmount(page);
    target.remove();
    projectsStore.select(LIBRARY);
    release?.();
    await settle();
    await settle();
    expect(fetched.slice(before).filter((url) => WORKSPACE_READS.test(url))).toEqual([]);
  });

  it('still reads them for a workspace', async () => {
    stubFetch(false);
    projectsStore.select(WORKSPACE);
    mountUi(Dashboard);
    await settle();
    await settle();
    expect(reads().some((url) => url.includes('/next_steps'))).toBe(true);
  });
});
