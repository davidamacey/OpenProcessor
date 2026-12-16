/**
 * The root load is the sign-in gate: a public page renders without a session and without the
 * project list; every other page reads the session first, and a 401 stops the page there.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api_errors';
import { projectsStore } from '$stores/projects.svelte';

const calls = vi.hoisted(() => ({ getSession: vi.fn() }));
vi.mock('$lib/api_account', () => ({ getSession: calls.getSession }));
vi.mock('$lib/annotations/deploymentProfiles', () => ({
  loadDeploymentProfiles: vi.fn(async () => undefined),
}));

import { load } from './+layout';

const SESSION = { user: { display_name: 'Sam' } };
const at = (path: string) => ({
  route: { id: null },
  url: new URL(`http://x${path}`),
  untrack: <T>(fn: () => T): T => fn(),
});

describe('root load', () => {
  let loadProjects: ReturnType<typeof vi.spyOn>;
  beforeEach(() => {
    calls.getSession.mockReset();
    loadProjects = vi.spyOn(projectsStore, 'load').mockResolvedValue(undefined as never);
  });
  afterEach(() => vi.restoreAllMocks());

  it.each([
    '/login',
    '/setup/abc123',
    '/unsubscribe/abc123',
    '/s',
    '/s/l/c4d9e2b7',
    '/s/portugal-2019',
  ])('renders %s with no session read and no project list', async (path) => {
    const data = await load(at(path));
    expect(calls.getSession).not.toHaveBeenCalled();
    expect(loadProjects).not.toHaveBeenCalled();
    expect(data).toMatchObject({
      session: null,
      signedOut: false,
      projectsError: null,
    });
  });

  it.each(['/shared', '/shared/albums/x', '/settings'])(
    'keeps %s behind the sign-in gate (only /s is public by its prefix)',
    async (path) => {
      calls.getSession.mockResolvedValue(SESSION);
      await load(at(path));
      expect(calls.getSession).toHaveBeenCalledTimes(1);
    },
  );

  it('reads the session before the project list on every other page', async () => {
    calls.getSession.mockResolvedValue(SESSION);
    const data = await load(at('/p/default/dashboard'));
    expect(calls.getSession).toHaveBeenCalledTimes(1);
    expect(loadProjects).toHaveBeenCalledTimes(1);
    expect(data.session).toBe(SESSION);
    expect(data.signedOut).toBe(false);
  });

  it('stops at a 401: no project list, children told to stop', async () => {
    calls.getSession.mockRejectedValue(new ApiError(401, '/x', { detail: 'no' }));
    const data = await load(at('/account'));
    expect(loadProjects).not.toHaveBeenCalled();
    expect(data.signedOut).toBe(true);
    expect(data.projectsError).toBeTruthy();
  });

  it('shows another failure as the blocking error', async () => {
    calls.getSession.mockRejectedValue(new ApiError(500, '/x', { detail: 'broke' }));
    const data = await load(at('/account'));
    expect(data.signedOut).toBe(false);
    expect(data.projectsError).toContain('broke');
  });
});
