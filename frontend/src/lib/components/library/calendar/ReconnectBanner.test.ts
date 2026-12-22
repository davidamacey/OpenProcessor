import { describe, expect, it, vi } from 'vitest';
import type { CalendarAccount } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import ReconnectBanner from './ReconnectBanner.svelte';

const said = (code: string): string =>
  mountUi(ReconnectBanner, {
    account: { display_name: 'sam', last_error: code } as unknown as CalendarAccount,
    onreconnect: vi.fn(),
  }).textContent!;

describe('ReconnectBanner', () => {
  it('says the stored reason code in words', () => {
    expect(said('caldav_auth_failed')).toContain(
      'The server refused the user name or password.',
    );
    expect(said('grant_revoked')).toContain('Google no longer accepts this connection.');
    expect(said('secret_unreadable')).toContain('can no longer be read');
    expect(said('secret_unreadable')).not.toContain('secret_unreadable');
  });
});
