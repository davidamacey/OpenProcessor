import { flushSync } from 'svelte';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import { account, never, q } from '$components/account/testSupport';

const state = vi.hoisted(() => ({
  page: { url: new URL('http://x/account'), params: {}, data: {} },
}));
vi.mock('$app/state', () => state);
vi.mock('$app/navigation', () => ({ goto: vi.fn(), replaceState: vi.fn() }));

const api = vi.hoisted(() => ({
  getAccount: vi.fn(),
  listSessions: vi.fn(),
  listPasskeys: vi.fn(),
}));
vi.mock('$lib/api_account', async (orig) => ({
  ...(await orig<typeof import('$lib/api_account')>()),
  ...api,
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
  });

  it('has a title, a way back and the tabs', async () => {
    api.getAccount.mockResolvedValue(account());
    const el = open();
    expect(el.querySelector('h1')!.textContent).toBe('Account');
    expect(q(el, 'page-back')).not.toBeNull();
    const labels = [...el.querySelectorAll('nav a')].map((a) => a.textContent!.trim());
    expect(labels).toEqual(['Profile', 'Sign-in', 'Sessions']);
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
    api.listSessions.mockResolvedValue({ items: [], next_cursor: null });
    const el = open('?tab=sessions');
    await vi.waitFor(() => expect(q(el, 'empty-state')).not.toBeNull());
    expect(body(el).textContent).toContain('Sessions');
  });

  it('Sign-in has the password form only for an account that has a password', async () => {
    api.getAccount.mockResolvedValue(account());
    let el = open('?tab=sign-in');
    await vi.waitFor(() => expect(q(el, 'password-change-form')).not.toBeNull());
    api.getAccount.mockResolvedValue(account({ has_password: false }));
    el = open('?tab=sign-in');
    await vi.waitFor(() => expect(body(el).textContent).toContain('Passkeys'));
    expect(q(el, 'password-change-form')).toBeNull();
  });
});
