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
});
