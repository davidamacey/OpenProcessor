import { describe, expect, it, vi } from 'vitest';
import type { CalendarAccount } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import DisconnectDialog from './DisconnectDialog.svelte';

vi.mock('$lib/api_libraryCalendar', () => ({ disconnectAccount: vi.fn() }));

const account: CalendarAccount = {
  account_id: 'a1',
  provider: 'google',
  display_name: 'anna@example.org',
  status: 'active',
  last_sync_at: null,
  last_error: null,
  sources_enabled: 2,
  n_events: 412,
  n_matches: 1,
};

describe('DisconnectDialog', () => {
  it('says how many events and matches deleting them takes with it', () => {
    const view = mountUi(DisconnectDialog, {
      account,
      onclose: () => {},
      ondone: () => {},
    });
    expect(view.textContent).toContain('Delete the 412 stored events and 1 match too');
  });
});
