import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { testProject } from '$lib/test/fixtures/projects';
import { toastStore } from '$stores/toast.svelte';
import { calendarSignInTarget, signInReturnOf } from './signIn';

const HOME = testProject({ slug: 'holiday', kind: 'library' });
const WORKSPACE = testProject({ slug: 'labels' });
const BUSY = testProject({ slug: 'busy', kind: 'library', selectable: false });
const RETURN = 'http://127.0.0.1:5184/?state=holiday.Zr_9-k&code=4%2F0A&scope=calendar';

function answer(status: number, body: unknown): ReturnType<typeof vi.fn> {
  const fetchMock = vi.fn(
    async () =>
      new Response(JSON.stringify(body), {
        status,
        headers: { 'content-type': 'application/json' },
      }),
  );
  vi.stubGlobal('fetch', fetchMock);
  return fetchMock;
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  toastStore.toasts = [];
});

describe('the address Google sends the browser back to', () => {
  it('reads the library slug from the served state, and keeps the whole address', () => {
    expect(signInReturnOf(new URL(RETURN))).toEqual({
      slug: 'holiday',
      redirectedUrl: RETURN,
    });
  });

  it('is also a return when the person cancelled at Google (error and state, no code)', () => {
    const cancelled = 'http://127.0.0.1:5184/?error=access_denied&state=holiday.Zr_9-k';
    expect(signInReturnOf(new URL(cancelled))).toEqual({
      slug: 'holiday',
      redirectedUrl: cancelled,
    });
  });

  it.each([
    ['no code and no error', 'http://x/?state=holiday.abc'],
    ['no state', 'http://x/?code=1'],
    ['an error but no state', 'http://x/?error=access_denied'],
    ['a state with no slug', 'http://x/?state=.abc&code=1'],
    ['a state with no dot', 'http://x/?state=abc&code=1'],
    ['a plain visit', 'http://x/'],
  ])('is not a sign-in return: %s', (_why, address) => {
    expect(signInReturnOf(new URL(address))).toBeNull();
  });
});

describe('finishing the sign-in on the root page', () => {
  beforeEach(() => {
    vi.spyOn(Storage.prototype, 'setItem');
  });

  it('posts the address to the library the state names and goes to its calendars', async () => {
    const fetchMock = answer(200, { account_id: 'a1' });
    const target = await calendarSignInTarget(new URL(RETURN), [WORKSPACE, HOME]);
    expect(target).toBe('/p/holiday/library/calendars');
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe(`${HOME.prefix}/library/calendar/accounts/google/complete`);
    expect(init.method).toBe('POST');
    expect(JSON.parse(init.body as string)).toEqual({ redirected_url: RETURN });
    expect(toastStore.toasts.map((t) => [t.kind, t.text])).toEqual([
      ['success', 'Google Calendar is connected'],
    ]);
  });

  it('a sign-in cancelled at Google is posted to the library, shows the served refusal and opens its calendars', async () => {
    const cancelled = 'http://127.0.0.1:5184/?error=access_denied&state=holiday.Zr_9-k';
    const fetchMock = answer(400, {
      detail: {
        error: 'oauth_cancelled',
        message: 'The Google sign-in was cancelled; nothing was connected',
      },
    });
    const target = await calendarSignInTarget(new URL(cancelled), [HOME]);
    expect(target).toBe('/p/holiday/library/calendars');
    const [, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(JSON.parse(init.body as string)).toEqual({ redirected_url: cancelled });
    expect(toastStore.toasts.map((t) => [t.kind, t.text])).toEqual([
      ['error', 'The Google sign-in was cancelled; nothing was connected'],
    ]);
  });

  it('never keeps the address, the state or the code in storage', async () => {
    answer(200, { account_id: 'a1' });
    await calendarSignInTarget(new URL(RETURN), [HOME]);
    expect(Storage.prototype.setItem).not.toHaveBeenCalled();
  });

  it('says what the server said and still opens the calendars page, so the person can try again', async () => {
    answer(400, { detail: 'That sign-in has expired. Start again from Calendars.' });
    const target = await calendarSignInTarget(new URL(RETURN), [HOME]);
    expect(target).toBe('/p/holiday/library/calendars');
    expect(toastStore.toasts.map((t) => [t.kind, t.text])).toEqual([
      ['error', 'That sign-in has expired. Start again from Calendars.'],
    ]);
  });

  it.each([
    ['a project that is not listed', [WORKSPACE]],
    ['a project that is not a library', [testProject({ slug: 'holiday' })]],
    ['a library that cannot be opened', [{ ...BUSY, slug: 'holiday' }]],
  ])('leaves the visit alone for %s', async (_why, projects) => {
    const fetchMock = answer(200, {});
    expect(await calendarSignInTarget(new URL(RETURN), projects)).toBeNull();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('is not triggered by a visit with no return', async () => {
    const fetchMock = answer(200, {});
    expect(await calendarSignInTarget(new URL('http://x/'), [HOME])).toBeNull();
    expect(fetchMock).not.toHaveBeenCalled();
  });
});
