/**
 * The route loads that carry the active project in the URL path:
 * `/` and the legacy bare paths redirect under `/p/<served default>`
 * with the query string kept, and `/p/[project]`'s layout resolves the
 * slug — selecting it (moving `scoped()`) only when the server lists it
 * as selectable.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { isHttpError, isRedirect } from '@sveltejs/kit';
import { API_PREFIX, scoped } from '$lib/api';
import { projectsStore } from '$stores/projects.svelte';
import { capabilitiesStore } from '$stores/capabilities.svelte';
import { testCapabilities } from '$lib/test/fixtures/capabilities';
import { testProject } from '$lib/test/fixtures/projects';
import { load as rootLoad } from './+page';
import { load as legacyLoad } from './[...legacy]/+page';
import { load as projectLayoutLoad } from './p/[project]/+layout';

const DEFAULT = testProject({ slug: 'default', prefix: API_PREFIX, is_default: true });
const HOME = testProject({ slug: 'holiday', kind: 'library' });
const ALPHA = testProject({ slug: 'alpha' });
const WIP = testProject({
  slug: 'wip',
  status: 'building',
  selectable: false,
  writable: false,
});

/** Runs a load and returns where it redirected, or the thrown error. */
async function outcome(
  run: () => unknown,
): Promise<{ location?: string; status?: number }> {
  try {
    await run();
  } catch (e) {
    if (isRedirect(e)) return { location: e.location, status: e.status };
    if (isHttpError(e)) return { status: e.status };
    throw e;
  }
  return {};
}

const parent = async () => ({ apiBase: '', projectsError: null });

const call = async (
  fn: (event: never) => unknown,
  event: Record<string, unknown>,
): Promise<Record<string, unknown>> =>
  (await fn({
    parent,
    route: { id: null },
    untrack: <T>(f: () => T) => f(),
    ...event,
  } as never)) as Record<string, unknown>;

beforeEach(() => {
  projectsStore.list = [DEFAULT, ALPHA, WIP, HOME];
  projectsStore.defaultSlug = 'default';
  projectsStore.listComplete = true;
  capabilitiesStore.reset();
  sessionStorage.clear();
});

afterEach(() => {
  vi.unstubAllGlobals();
  projectsStore.select(DEFAULT);
});

describe('/ and the legacy bare paths', () => {
  it('/ goes to the served default project, query kept, when the person has no library', async () => {
    projectsStore.list = [DEFAULT, ALPHA, WIP];
    const r = await outcome(() => call(rootLoad, { url: new URL('http://x/?a=1') }));
    expect(r).toEqual({ location: '/p/default/dashboard?a=1', status: 307 });
  });

  it('follows the served default_slug, not a hardcoded one', async () => {
    projectsStore.list = [DEFAULT, ALPHA, WIP];
    projectsStore.defaultSlug = 'alpha';
    const r = await outcome(() => call(rootLoad, { url: new URL('http://x/') }));
    expect(r.location).toBe('/p/alpha/dashboard');
  });

  describe('landing after sign-in', () => {
    const SECOND = testProject({ slug: 'family', kind: 'library' });

    it('a person with a library lands on it, not on the workspace default', async () => {
      const r = await outcome(() => call(rootLoad, { url: new URL('http://x/') }));
      expect(r).toEqual({ location: '/p/holiday/library', status: 307 });
    });

    it('the served default wins when it is itself a library', async () => {
      projectsStore.list = [DEFAULT, HOME, SECOND];
      projectsStore.defaultSlug = 'family';
      const r = await outcome(() => call(rootLoad, { url: new URL('http://x/') }));
      expect(r.location).toBe('/p/family/library');
    });

    it('with several libraries it opens the one this tab used last', async () => {
      projectsStore.list = [DEFAULT, HOME, SECOND];
      sessionStorage.setItem('op.lastProject.library', 'family');
      const r = await outcome(() => call(rootLoad, { url: new URL('http://x/') }));
      expect(r.location).toBe('/p/family/library');
    });

    it('with several libraries and no recent one it opens the project list, never a guess', async () => {
      projectsStore.list = [DEFAULT, HOME, SECOND];
      const r = await outcome(() => call(rootLoad, { url: new URL('http://x/') }));
      expect(r.location).toBe('/projects');
    });

    it('a person with no library on a library-only install is led to create one', async () => {
      projectsStore.list = [DEFAULT];
      capabilitiesStore.doc = testCapabilities();
      const r = await outcome(() => call(rootLoad, { url: new URL('http://x/') }));
      expect(r).toEqual({ location: '/projects?create=library', status: 307 });
    });

    it('does not claim "no library" from a page that is not the whole list', async () => {
      projectsStore.list = [DEFAULT];
      projectsStore.listComplete = false;
      capabilitiesStore.doc = testCapabilities();
      const r = await outcome(() => call(rootLoad, { url: new URL('http://x/') }));
      expect(r.location).toBe('/p/default/dashboard');
    });
  });

  it('the return from Google sign-in finishes in the library the state names', async () => {
    const fetchMock = vi.fn(
      async (_url: string) =>
        new Response('{"account_id":"a1"}', {
          headers: { 'content-type': 'application/json' },
        }),
    );
    vi.stubGlobal('fetch', fetchMock);
    const address = 'http://x/?state=holiday.Zr9k&code=4%2F0A';
    const r = await outcome(() => call(rootLoad, { url: new URL(address) }));
    expect(r).toEqual({ location: '/p/holiday/library/calendars', status: 307 });
    expect(fetchMock.mock.calls.map((c) => String(c[0]))).toEqual([
      `${HOME.prefix}/library/calendar/accounts/google/complete`,
    ]);
  });

  it.each([
    ['a code', 'state=alpha.Zr9k&code=1'],
    ['a cancel', 'error=access_denied&state=alpha.Zr9k'],
    ['an unknown library', 'state=nowhere.Zr9k&code=1'],
  ])(
    'a return that no library can finish (%s) goes to the dashboard without the sign-in query',
    async (_why, query) => {
      const fetchMock = vi.fn();
      vi.stubGlobal('fetch', fetchMock);
      const r = await outcome(() =>
        call(rootLoad, { url: new URL(`http://x/?${query}`) }),
      );
      expect(r).toEqual({ location: '/p/default/dashboard', status: 307 });
      // an unlisted library is read by its slug (it may sit past the served page); nothing is posted
      const urls = fetchMock.mock.calls.map(([u]) => String(u));
      expect(urls.every((u) => /\/projects\/nowhere$/.test(u))).toBe(true);
    },
  );

  it('a cancel at Google finishes in the library the state names and opens its calendars', async () => {
    const fetchMock = vi.fn(
      async (_url: string) =>
        new Response(
          '{"detail":{"error":"oauth_cancelled","message":"Cancelled; nothing was connected"}}',
          { status: 400, headers: { 'content-type': 'application/json' } },
        ),
    );
    vi.stubGlobal('fetch', fetchMock);
    const address = 'http://x/?error=access_denied&state=holiday.Zr9k';
    const r = await outcome(() => call(rootLoad, { url: new URL(address) }));
    expect(r).toEqual({ location: '/p/holiday/library/calendars', status: 307 });
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it('a bare section path keeps its sub-path and query', async () => {
    const r = await outcome(() =>
      call(legacyLoad, { url: new URL('http://x/classes?tab=regions&crop_id=c1') }),
    );
    expect(r).toEqual({
      location: '/p/default/classes?tab=regions&crop_id=c1',
      status: 307,
    });
    const nested = await outcome(() =>
      call(legacyLoad, { url: new URL('http://x/workspace?view=clusters') }),
    );
    expect(nested.location).toBe('/p/default/workspace?view=clusters');
  });

  it('the retired page paths are the 404', async () => {
    for (const path of [
      '/clusters',
      '/clusters/12',
      '/review',
      '/review?tab=all',
      '/map',
      '/audit',
      '/label-ops',
      '/near-duplicates',
    ]) {
      const r = await outcome(() =>
        call(legacyLoad, { url: new URL(`http://x${path}`) }),
      );
      expect(r).toEqual({ status: 404 });
    }
  });

  it('anything else is a 404', async () => {
    const r = await outcome(() => call(legacyLoad, { url: new URL('http://x/nope') }));
    expect(r).toEqual({ status: 404 });
  });

  it('with nothing selectable, both go to the project list', async () => {
    projectsStore.list = [WIP];
    expect(
      (await outcome(() => call(rootLoad, { url: new URL('http://x/') }))).location,
    ).toBe('/projects');
    expect(
      (await outcome(() => call(legacyLoad, { url: new URL('http://x/classes') })))
        .location,
    ).toBe('/projects');
  });
});

describe('/p/[project] layout', () => {
  function stubScopedBoot(): ReturnType<typeof vi.fn> {
    const fetchMock = vi.fn(async (url: string) => {
      if (String(url).endsWith('/health')) {
        return new Response(JSON.stringify({ status: 'ok', region_profile: null }), {
          headers: { 'content-type': 'application/json' },
        });
      }
      return new Response('{"detail":"not found"}', {
        status: 404,
        headers: { 'content-type': 'application/json' },
      });
    });
    vi.stubGlobal('fetch', fetchMock);
    return fetchMock;
  }

  it('selects a listed selectable slug and boots it on its served prefix', async () => {
    const fetchMock = stubScopedBoot();
    const data = await call(projectLayoutLoad, {
      params: { project: 'alpha' },
      url: new URL('http://x/p/alpha/dashboard'),
    });
    expect(data.resolution).toMatchObject({ kind: 'ok', project: { slug: 'alpha' } });
    expect(projectsStore.current?.slug).toBe('alpha');
    expect(scoped()).toBe(ALPHA.prefix);
    const urls = fetchMock.mock.calls.map((c) => String(c[0]));
    expect(urls).toContain(`${ALPHA.prefix}/health`);
    expect(urls.every((u) => u.startsWith(ALPHA.prefix))).toBe(true);
  });

  it('a served non-selectable slug is "unavailable" and never becomes active', async () => {
    const fetchMock = stubScopedBoot();
    const data = await call(projectLayoutLoad, {
      params: { project: 'wip' },
      url: new URL('http://x/p/wip/dashboard'),
    });
    expect(data.resolution).toMatchObject({
      kind: 'unavailable',
      project: { slug: 'wip' },
    });
    expect(projectsStore.current?.slug).toBe('default');
    expect(scoped()).toBe(API_PREFIX);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('an unknown slug is "not found" (after one GET /projects/{slug}) and fires nothing scoped', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({ detail: { error: 'project_not_found', message: 'no' } }),
        {
          status: 404,
          headers: { 'content-type': 'application/json' },
        },
      ),
    );
    vi.stubGlobal('fetch', fetchMock);
    const data = await call(projectLayoutLoad, {
      params: { project: 'ghost' },
      url: new URL('http://x/p/ghost/dashboard'),
    });
    expect(data.resolution).toEqual({ kind: 'not_found', slug: 'ghost' });
    expect(fetchMock.mock.calls.map((c) => String(c[0]))).toEqual([
      `${API_PREFIX}/projects/ghost`,
    ]);
    expect(scoped()).toBe(API_PREFIX);
  });
});

describe('/p/[project] layout for a library', () => {
  const LIB = testProject({ slug: 'lib', kind: 'library' });
  const open = (path: string) =>
    call(projectLayoutLoad, {
      params: { project: 'lib' },
      url: new URL(`http://x/p/lib${path}`),
    });
  const asked = (fetchMock: ReturnType<typeof vi.fn>) =>
    fetchMock.mock.calls.map((c) => String(c[0]));

  beforeEach(() => {
    projectsStore.list = [DEFAULT, ALPHA, LIB];
  });

  function stubFetch(): ReturnType<typeof vi.fn> {
    const fetchMock = vi.fn(async () => new Response('{}', { status: 404 }));
    vi.stubGlobal('fetch', fetchMock);
    return fetchMock;
  }

  it('sends a workspace section to the library home before any scoped call', async () => {
    const fetchMock = stubFetch();
    expect(await outcome(() => open('/workspace'))).toEqual({
      location: '/p/lib/library',
      status: 307,
    });
    expect(await outcome(() => open('/train'))).toEqual({
      location: '/p/lib/library',
      status: 307,
    });
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('opens a library section and never asks the workspace map', async () => {
    const fetchMock = stubFetch();
    const data = await open('/library/albums');
    expect(data.resolution).toMatchObject({ kind: 'ok', project: { slug: 'lib' } });
    expect(asked(fetchMock).some((u) => u.endsWith('/map'))).toBe(false);
  });

  it('a workspace still asks for its map and keeps every section', async () => {
    const fetchMock = stubFetch();
    await call(projectLayoutLoad, {
      params: { project: 'alpha' },
      url: new URL('http://x/p/alpha/workspace'),
    });
    expect(asked(fetchMock).some((u) => u.endsWith('/map'))).toBe(true);
  });
});
