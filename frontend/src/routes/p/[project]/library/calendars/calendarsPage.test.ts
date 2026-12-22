import { describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import { getCalendarAccounts } from '$lib/api_libraryCalendar';
import Page from './+page.svelte';

vi.mock('$lib/api_libraryCalendar', () => ({
  getCalendarAccounts: vi.fn(() => new Promise(() => {})),
  syncAccount: vi.fn(),
  connectCaldav: vi.fn(),
  getCaldavConnection: vi.fn(() => new Promise(() => {})),
  startGoogle: vi.fn(),
  getCalendarEvents: vi.fn(() => new Promise(() => {})),
  linkBirthdayPerson: vi.fn(),
}));
vi.mock('$components/library/calendar/AccountList.svelte', () => ({ default: () => {} }));
vi.mock('$components/library/calendar/AlbumSuggestions.svelte', () => ({
  default: () => {},
}));
vi.mock('$components/library/calendar/CalendarMatches.svelte', () => ({
  default: () => {},
}));
vi.mock('$components/library/calendar/BirthdayLinks.svelte', () => ({
  default: () => {},
}));
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));

describe('Calendars page loading', () => {
  it('has the shape of the page: the two connect buttons, an account row and the suggestions', () => {
    const el = mountUi(Page);
    const loading = el.querySelector('[data-testid="calendars-loading"]')!;
    expect(
      loading.querySelector('[data-testid="calendars-loading-account"]'),
    ).not.toBeNull();
    expect(
      loading.querySelectorAll(
        '[data-testid="calendars-loading-sections"] [role="status"]',
      ),
    ).toHaveLength(4);
    expect(el.querySelector('header')!.querySelectorAll('[role="status"]')).toHaveLength(
      2,
    );
  });
});

describe('Calendars page words', () => {
  it('names the calendar file or link, not its format, and the missing Google setup in plain words', async () => {
    vi.mocked(getCalendarAccounts).mockResolvedValueOnce({
      accounts: [],
      google_client_configured: false,
      labels: { decided_by: {} },
    } as never);
    const el = mountUi(Page);
    await new Promise((r) => setTimeout(r, 0));
    flushSync();
    expect(el.querySelector('[data-testid="add-ics"]')!.textContent!.trim()).toBe(
      'Add a calendar file or link',
    );
    const note = el.querySelector('[data-testid="google-not-configured"]')!.textContent!;
    expect(note).not.toContain('ICS');
    expect(note).not.toContain('client file');
  });
});

describe('Calendars page, CalDAV', () => {
  const served = (accounts: unknown[]) =>
    vi.mocked(getCalendarAccounts).mockResolvedValue({
      accounts,
      google_client_configured: true,
      labels: { decided_by: {} },
    } as never);
  const settle = async () => {
    await new Promise((r) => setTimeout(r, 0));
    flushSync();
  };

  it('reconnects a CalDAV account with the CalDAV dialog, never the Google one', async () => {
    served([
      {
        account_id: 'c1',
        provider: 'caldav',
        display_name: 'sam @ cloud.example.org',
        status: 'needs_reauth',
        last_error: 'caldav_auth_failed',
        sources_enabled: 1,
        last_sync_at: null,
      },
    ]);
    const el = mountUi(Page);
    await settle();
    el.querySelector<HTMLButtonElement>(
      '[data-testid="reconnect-banner"] button',
    )!.click();
    await settle();
    expect(document.querySelector('[data-testid="caldav-dialog"]')).not.toBeNull();
    expect(document.querySelector('[data-testid="connect-google-dialog"]')).toBeNull();
  });

  it('offers to connect a CalDAV calendar when nothing is connected', async () => {
    served([]);
    const el = mountUi(Page);
    await settle();
    el.querySelector<HTMLButtonElement>('[data-testid="connect-caldav"]')!.click();
    await settle();
    expect(document.querySelector('[data-testid="caldav-dialog"]')).not.toBeNull();
  });
});
