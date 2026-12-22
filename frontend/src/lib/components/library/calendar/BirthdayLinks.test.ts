import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import { ApiError } from '$lib/api_errors';
import BirthdayLinks from './BirthdayLinks.svelte';

const getCalendarEvents = vi.fn();
const linkBirthdayPerson = vi.fn();
vi.mock('$lib/api_libraryCalendar', () => ({
  getCalendarEvents: (...a: unknown[]) => getCalendarEvents(...a),
  linkBirthdayPerson: (...a: unknown[]) => linkBirthdayPerson(...a),
}));
const getPeople = vi.fn();
vi.mock('$lib/api_libraryPeople', () => ({
  PEOPLE_PAGE_LIMIT: 60,
  getPeople: (...a: unknown[]) => getPeople(...a),
}));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const q = <T extends HTMLElement = HTMLElement>(id: string) =>
  document.querySelector<T>(`[data-testid="${id}"]`)!;
const row = (over: Record<string, unknown> = {}) => ({
  calendar_event_id: 'e1',
  summary: 'Anna birthday',
  start: '2027-03-04',
  person_id: null,
  person_name: null,
  ...over,
});
const page = (events: unknown[]) => ({
  events,
  next_cursor: null,
  total: events.length,
  total_capped: false,
  total_unknown: false,
});

beforeEach(() => {
  getCalendarEvents.mockReset();
  linkBirthdayPerson.mockReset();
  getPeople.mockReset();
  document.body.innerHTML = '';
});

describe('BirthdayLinks', () => {
  it('reads the birthdays of the year ahead and says whom each is linked to', async () => {
    getCalendarEvents.mockResolvedValue(
      page([row(), row({ calendar_event_id: 'e2', person_id: 'p1', person_name: 'Bo' })]),
    );
    mountUi(BirthdayLinks);
    await settle();
    const query = getCalendarEvents.mock.calls[0]![0];
    expect(query.event_type).toBe('birthday');
    const days = (Date.parse(query.to) - Date.parse(query.from)) / 86_400_000;
    expect(days).toBe(365);
    const rows = [...document.querySelectorAll('[data-testid="birthday-row"]')];
    expect(rows[0]!.textContent).toContain('No person linked');
    expect(rows[1]!.textContent).toContain('Bo');
  });

  it('says there are no birthdays, and shows a failed read with Retry', async () => {
    getCalendarEvents.mockResolvedValue(page([]));
    mountUi(BirthdayLinks);
    await settle();
    expect(document.body.textContent).toContain('No birthdays');
    document.body.innerHTML = '';
    getCalendarEvents.mockRejectedValue(new ApiError(500, '/x', { detail: 'boom' }));
    mountUi(BirthdayLinks);
    await settle();
    expect(document.body.textContent).toContain('Your birthdays did not load');
  });

  it('links the picked person and reads the list again', async () => {
    getCalendarEvents.mockResolvedValue(page([row()]));
    getPeople.mockResolvedValue({
      people: [{ person_id: 'p1', name: 'Anna', photo_count: 3, cover_url: null }],
      next_cursor: null,
      total: 1,
      total_capped: false,
      total_unknown: false,
    });
    linkBirthdayPerson.mockResolvedValue({ n_entries: 1 });
    mountUi(BirthdayLinks);
    await settle();
    q('birthday-link').click();
    await settle();
    q('picker-person').click();
    await settle();
    expect(linkBirthdayPerson).toHaveBeenCalledWith('e1', 'p1');
    expect(getCalendarEvents).toHaveBeenCalledTimes(2);
  });

  it('removes a link with a null person', async () => {
    getCalendarEvents.mockResolvedValue(
      page([row({ person_id: 'p1', person_name: 'Bo' })]),
    );
    linkBirthdayPerson.mockResolvedValue({ n_entries: 1 });
    mountUi(BirthdayLinks);
    await settle();
    q('birthday-unlink').click();
    await settle();
    expect(linkBirthdayPerson).toHaveBeenCalledWith('e1', null);
  });
});
