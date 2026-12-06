import { flushSync } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';

const state = vi.hoisted(() => ({
  page: {
    url: new URL('http://x/p/default/dashboard'),
    data: {} as Record<string, unknown>,
  },
}));
vi.mock('$app/state', () => state);

const api = vi.hoisted(() => ({ logout: vi.fn() }));
vi.mock('$lib/api_account', async (orig) => ({
  ...(await orig<typeof import('$lib/api_account')>()),
  logout: api.logout,
}));

import { setNavigator } from '$lib/api';
import AccountMenu from './AccountMenu.svelte';

const session = {
  user: { display_name: 'Sam Owner', role: 'admin', role_label: 'Owner' },
};
const member = { user: { display_name: 'Ben', role: 'user', role_label: 'Member' } };

describe('AccountMenu', () => {
  const left = vi.fn();
  beforeEach(() => {
    left.mockReset();
    api.logout.mockReset();
    setNavigator(left, true);
  });
  afterEach(() => setNavigator(null, true));

  it('shows nothing without a session (a public page)', () => {
    state.page.data = {};
    const el = mountUi(AccountMenu, { onabout: vi.fn() });
    expect(el.querySelector('[data-testid="account-menu"]')).toBeNull();
  });

  it('names the person, links to the account page and signs out to the sign-in page', async () => {
    state.page.data = { session };
    api.logout.mockResolvedValue({ end_session_url: null });
    const el = mountUi(AccountMenu, { onabout: vi.fn() });
    const trigger = el.querySelector<HTMLButtonElement>('[data-testid="account-menu"]')!;
    expect(trigger.getAttribute('aria-label')).toBe('Account: Sam Owner');
    trigger.click();
    flushSync();
    const who = document.querySelector('[data-testid="account-menu-who"]')!;
    expect(who.textContent).toContain('Sam Owner (Owner)');
    expect(
      document
        .querySelector('[data-testid="account-menu-account"]')!
        .getAttribute('href'),
    ).toBe('/account');
    const shared = document.querySelector('[data-testid="account-menu-shared"]')!;
    expect(shared.textContent).toContain('Shared with me');
    expect(shared.getAttribute('href')).toBe('/shared');
    document
      .querySelector<HTMLButtonElement>('[data-testid="account-menu-sign-out"]')!
      .click();
    await vi.waitFor(() => expect(left).toHaveBeenCalledWith('/login'));
  });

  it("goes to the provider's end-session address when the answer carries one", async () => {
    state.page.data = { session };
    api.logout.mockResolvedValue({ end_session_url: 'https://idp.example.test/logout' });
    const el = mountUi(AccountMenu, { onabout: vi.fn() });
    el.querySelector<HTMLButtonElement>('[data-testid="account-menu"]')!.click();
    flushSync();
    document
      .querySelector<HTMLButtonElement>('[data-testid="account-menu-sign-out"]')!
      .click();
    await vi.waitFor(() =>
      expect(left).toHaveBeenCalledWith('https://idp.example.test/logout'),
    );
  });

  it('an administrator is offered Users and the audit log, and a member is not', () => {
    state.page.data = { session };
    const el = mountUi(AccountMenu, { onabout: vi.fn() });
    el.querySelector<HTMLButtonElement>('[data-testid="account-menu"]')!.click();
    flushSync();
    expect(
      document.querySelector('[data-testid="account-menu-users"]')!.getAttribute('href'),
    ).toBe('/admin/users');
    expect(
      document.querySelector('[data-testid="account-menu-audit"]')!.getAttribute('href'),
    ).toBe('/admin/audit');
    document.body.innerHTML = '';
    state.page.data = { session: member };
    const other = mountUi(AccountMenu, { onabout: vi.fn() });
    other.querySelector<HTMLButtonElement>('[data-testid="account-menu"]')!.click();
    flushSync();
    expect(document.querySelector('[data-testid="account-menu-account"]')).not.toBeNull();
    expect(document.querySelector('[data-testid="account-menu-users"]')).toBeNull();
    expect(document.querySelector('[data-testid="account-menu-audit"]')).toBeNull();
  });

  it('lists the same items in a fixed order, grouped, each with an icon', () => {
    const order = (el: Element) =>
      [...el.querySelectorAll('[role="menuitem"]')].map((i) => i.textContent?.trim());
    state.page.data = { session };
    const el = mountUi(AccountMenu, { onabout: vi.fn() });
    el.querySelector<HTMLButtonElement>('[data-testid="account-menu"]')!.click();
    flushSync();
    const menu = document.querySelector('[role="menu"]')!;
    expect(order(menu)).toEqual([
      'Sam Owner (Owner)',
      'Account',
      'Settings',
      'Shared with me',
      'Users',
      'Audit log',
      'About',
      'Sign out',
    ]);
    expect(
      [...menu.querySelectorAll('[role="group"]')].map((g) =>
        g.getAttribute('aria-label'),
      ),
    ).toEqual(['Account and settings', 'Administration', 'About', 'Session']);
    expect(menu.querySelectorAll('[role="separator"]')).toHaveLength(4);
    for (const item of menu.querySelectorAll('[role="menuitem"]:not([disabled])'))
      expect(item.querySelector('svg'), item.textContent ?? '').not.toBeNull();
    document.body.innerHTML = '';
    state.page.data = { session: member };
    const other = mountUi(AccountMenu, { onabout: vi.fn() });
    other.querySelector<HTMLButtonElement>('[data-testid="account-menu"]')!.click();
    flushSync();
    expect(order(document.querySelector('[role="menu"]')!)).toEqual([
      'Ben (Member)',
      'Account',
      'Settings',
      'Shared with me',
      'About',
      'Sign out',
    ]);
  });

  it('opens About from its own entry', () => {
    state.page.data = { session: member };
    const onabout = vi.fn();
    const el = mountUi(AccountMenu, { onabout });
    el.querySelector<HTMLButtonElement>('[data-testid="account-menu"]')!.click();
    flushSync();
    document.querySelector<HTMLElement>('[data-testid="account-menu-about"]')!.click();
    expect(onabout).toHaveBeenCalledOnce();
  });
});
