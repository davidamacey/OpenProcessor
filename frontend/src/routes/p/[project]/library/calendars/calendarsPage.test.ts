import { describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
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
