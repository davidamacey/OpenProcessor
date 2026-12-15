import { flushSync } from 'svelte';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import { account, never, q, userSelf } from '$components/account/testSupport';

const state = vi.hoisted(() => ({
  page: { url: new URL('http://x/account'), params: {}, data: {} },
}));
vi.mock('$app/state', () => state);
vi.mock('$app/navigation', () => ({ goto: vi.fn(), replaceState: vi.fn() }));

const api = vi.hoisted(() => ({
  getAccount: vi.fn(),
  listSessions: vi.fn(),
  listPasskeys: vi.fn(),
  listApiKeys: vi.fn(),
  getAuthStatus: vi.fn(),
  getUsage: vi.fn(),
  listActivity: vi.fn(),
}));
vi.mock('$lib/api_account', async (orig) => ({
  ...(await orig<typeof import('$lib/api_account')>()),
  ...api,
}));

const sharing = vi.hoisted(() => ({
  getNotifications: vi.fn(),
  putNotifications: vi.fn(),
  listGroups: vi.fn(),
}));
vi.mock('$lib/api_sharing', async (orig) => ({
  ...(await orig<typeof import('$lib/api_sharing')>()),
  ...sharing,
}));

import Page from './+page.svelte';

const body = (el: HTMLElement) => q(el, 'account-body')!;
function open(search = ''): HTMLElement {
  state.page.url = new URL(`http://x/account${search}`);
  return mountUi(Page);
}

describe('account page', () => {
  beforeEach(() => {
    for (const f of Object.values(api)) f.mockReset();
    api.listSessions.mockReturnValue(never());
    api.listPasskeys.mockReturnValue(never());
    api.listApiKeys.mockReturnValue(never());
    api.listActivity.mockReturnValue(never());
    api.getAuthStatus.mockResolvedValue({ methods: [] });
    for (const f of Object.values(sharing)) f.mockReset();
    sharing.getNotifications.mockReturnValue(never());
    sharing.listGroups.mockReturnValue(never());
  });

  it('has a title; the sections and the way out belong to the settings layout', async () => {
    api.getAccount.mockResolvedValue(account());
    const el = open();
    expect(el.querySelector('h1')!.textContent).toBe('Account');
    expect(q(el, 'page-back')).toBeNull();
    expect(el.querySelector('nav')).toBeNull();
  });

  it('loading, then the profile tab by default', async () => {
    api.getAccount.mockReturnValue(never());
    let el = open();
    expect(
      body(el).querySelector('[role="status"][aria-label="Loading"]'),
    ).not.toBeNull();
    api.getAccount.mockResolvedValue(account());
    el = open();
    await vi.waitFor(() => expect(q(el, 'profile-form')).not.toBeNull());
  });

  it('a failed read shows the error and retries', async () => {
    api.getAccount.mockRejectedValueOnce(new Error('could not read'));
    const el = open();
    await vi.waitFor(() => expect(q(el, 'error-state')).not.toBeNull());
    api.getAccount.mockResolvedValue(account());
    q(el, 'error-state')!.querySelector('button')!.click();
    flushSync();
    await vi.waitFor(() => expect(q(el, 'profile-form')).not.toBeNull());
  });

  it('the tab is read from the address', async () => {
    api.getAccount.mockResolvedValue(account());
    api.listSessions.mockResolvedValue({ sessions: [], next_cursor: null });
    const el = open('?tab=sessions');
    await vi.waitFor(() => expect(q(el, 'empty-state')).not.toBeNull());
    expect(body(el).textContent).toContain('Sessions');
  });

  it('Sign-in has the password form only for an account that has a password', async () => {
    api.getAccount.mockResolvedValue(account());
    let el = open('?tab=sign-in');
    await vi.waitFor(() => expect(q(el, 'password-change-form')).not.toBeNull());
    api.getAccount.mockResolvedValue(
      account({ user: userSelf({ has_password: false }) }),
    );
    el = open('?tab=sign-in');
    await vi.waitFor(() => expect(body(el).textContent).toContain('Passkeys'));
    expect(q(el, 'password-change-form')).toBeNull();
  });

  it.each([
    ['api-keys', 'API keys'],
    ['locked-folder', 'Locked folder'],
    ['activity', 'Activity'],
  ])('the %s tab shows its own section', async (tab, heading) => {
    api.getAccount.mockResolvedValue(account());
    const el = open(`?tab=${tab}`);
    await vi.waitFor(() =>
      expect([...body(el).querySelectorAll('h2')].map((h) => h.textContent)).toContain(
        heading,
      ),
    );
  });

  it.each([
    ['email', 'Email', 'getNotifications'],
    ['groups', 'Groups', 'listGroups'],
  ] as const)('the %s tab shows its sharing section', async (tab, heading, read) => {
    api.getAccount.mockResolvedValue(account());
    const el = open(`?tab=${tab}`);
    await vi.waitFor(() =>
      expect([...body(el).querySelectorAll('h2')].map((h) => h.textContent)).toContain(
        heading,
      ),
    );
    expect(sharing[read]).toHaveBeenCalled();
  });

  it('an unknown tab falls back to the profile', async () => {
    api.getAccount.mockResolvedValue(account());
    const el = open('?tab=nonsense');
    await vi.waitFor(() => expect(q(el, 'profile-form')).not.toBeNull());
  });
});
