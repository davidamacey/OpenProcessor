import { describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import { getCalendarAccounts } from '$lib/api_libraryCalendar';
import Page from './+page.svelte';

vi.mock('$lib/api_libraryCalendar', () => ({
  getCalendarAccounts: vi.fn(() => new Promise(() => {})),
  syncAccount: vi.fn(),
}));
vi.mock('$components/library/calendar/AccountList.svelte', () => ({ default: () => {} }));
vi.mock('$components/library/calendar/AlbumSuggestions.svelte', () => ({
  default: () => {},
}));
vi.mock('$components/library/calendar/CalendarMatches.svelte', () => ({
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
