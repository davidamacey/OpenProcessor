import { describe, expect, it, vi } from 'vitest';
import type { CalendarAccount } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import AccountList from './AccountList.svelte';

vi.mock('./CalendarSources.svelte', () => ({ default: () => {} }));

describe('AccountList row', () => {
  it('keeps a readable text column and lets the acts wrap below it', () => {
    const el = mountUi(AccountList, {
      accounts: [
        {
          account_id: 'a1',
          provider: 'ics_file',
          display_name: 'calendar',
          status: 'active',
          sources_enabled: 1,
          last_sync_at: null,
        } as unknown as CalendarAccount,
      ],
      syncing: null,
      onsync: vi.fn(),
      onreconnect: vi.fn(),
      ondisconnect: vi.fn(),
      onchanged: vi.fn(),
    });
    const name = el.querySelector('p[title="calendar"]')!;
    expect(name.parentElement!.className).toContain('basis-56');
    expect(name.parentElement!.className).not.toContain('flex-1');
    expect(name.parentElement!.parentElement!.className).toContain('flex-wrap');
  });

  const account = (status: string) =>
    ({
      account_id: 'a1',
      provider: 'google',
      display_name: 'Family',
      status,
      sources_enabled: 1,
      last_sync_at: null,
    }) as unknown as CalendarAccount;
  const props = (status: string) => ({
    accounts: [account(status)],
    syncing: null,
    onsync: vi.fn(),
    onreconnect: vi.fn(),
    ondisconnect: vi.fn(),
    onchanged: vi.fn(),
  });

  it('names the act of the calendars button: Choose calendars', () => {
    const el = mountUi(AccountList, props('active'));
    const btn = el.querySelector('[data-testid="account-sources-toggle"]')!;
    expect(btn.textContent!.trim()).toBe('Choose calendars');
  });

  it('gives the reason Sync now is off through the button, so a touch screen shows it too', () => {
    const el = mountUi(AccountList, props('needs_reauth'));
    const sync = el.querySelector<HTMLButtonElement>('[data-testid="account-sync"]')!;
    expect(sync.getAttribute('aria-disabled')).toBe('true');
    expect(sync.getAttribute('title')).toBe(
      'Reconnect this account before it can be read',
    );
    expect(sync.parentElement!.querySelector('.btn-reason')).not.toBeNull();
  });
});
