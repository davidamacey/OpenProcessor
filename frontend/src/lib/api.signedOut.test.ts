// @vitest-environment jsdom
/**
 * A 401 that says "sign in" sends the page to the sign-in page once, keeping where it was; a
 * 401 that is a screen's own answer (a wrong password) and any public page do not move it.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { apiFetch, isPublicPath, setNavigator } from '$lib/api';

function answer401(error: string): void {
  vi.stubGlobal(
    'fetch',
    vi.fn(async () => {
      return new Response(JSON.stringify({ detail: { error, message: 'Sign in.' } }), {
        status: 401,
        headers: { 'content-type': 'application/json' },
      });
    }),
  );
}

describe('the 401 branch of apiFetch', () => {
  const left = vi.fn();
  beforeEach(() => {
    left.mockReset();
    setNavigator(left, true);
    window.history.replaceState(null, '', '/p/default/dashboard?tab=a');
  });
  afterEach(() => {
    vi.unstubAllGlobals();
    setNavigator(null, true);
  });

  it.each(['not_signed_in', 'session_expired', 'setup_required'])(
    'sends the page to /login with where it was, for %s',
    async (code) => {
      answer401(code);
      await expect(apiFetch('/curation/x')).rejects.toMatchObject({ status: 401 });
      expect(left).toHaveBeenCalledTimes(1);
      expect(left).toHaveBeenCalledWith(
        `/login?return_to=${encodeURIComponent('/p/default/dashboard?tab=a')}`,
      );
    },
  );

  it('redirects once however many calls fail', async () => {
    answer401('session_expired');
    await Promise.allSettled([apiFetch('/curation/a'), apiFetch('/curation/b')]);
    await apiFetch('/curation/c').catch(() => undefined);
    expect(left).toHaveBeenCalledTimes(1);
  });

  it('does not retry a 401', async () => {
    answer401('not_signed_in');
    await apiFetch('/curation/x').catch(() => undefined);
    expect(vi.mocked(fetch)).toHaveBeenCalledTimes(1);
  });

  it('leaves a screen-owned 401 (login_failed) alone', async () => {
    answer401('login_failed');
    await expect(
      apiFetch('/curation/auth/login', { method: 'POST' }),
    ).rejects.toBeTruthy();
    expect(left).not.toHaveBeenCalled();
  });

  it('never redirects from a public page', async () => {
    window.history.replaceState(null, '', '/login?return_to=%2F');
    answer401('not_signed_in');
    await apiFetch('/curation/auth/status').catch(() => undefined);
    expect(left).not.toHaveBeenCalled();
  });
});

describe('isPublicPath', () => {
  it('is the sign-in page and the setup pages only', () => {
    expect(isPublicPath('/login')).toBe(true);
    expect(isPublicPath('/setup/abc')).toBe(true);
    expect(isPublicPath('/account')).toBe(false);
    expect(isPublicPath('/p/default/login')).toBe(false);
    expect(isPublicPath('/loginx')).toBe(false);
  });
});
