import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { setScopedPrefix } from '$lib/api';
import { mountUi } from '$lib/test/mountUi';
import { toastStore } from '$stores/toast.svelte';
import EventDetail from './EventDetail.svelte';

const getEvent = vi.fn();
const patchEvent = vi.fn();
const createCalendarAlbum = vi.fn();
const acceptMatch = vi.fn();
const rejectMatch = vi.fn();
vi.mock('$lib/api_libraryCalendar', () => ({
  getEvent: (...a: unknown[]) => getEvent(...a),
  patchEvent: (...a: unknown[]) => patchEvent(...a),
  createCalendarAlbum: (...a: unknown[]) => createCalendarAlbum(...a),
  acceptMatch: (...a: unknown[]) => acceptMatch(...a),
  rejectMatch: (...a: unknown[]) => rejectMatch(...a),
}));
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));
vi.mock('$app/navigation', () => ({ goto: vi.fn() }));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};

const event = (over: Record<string, unknown> = {}) => ({
  event_id: 'ev1',
  kind: 'event',
  title: 'Easter',
  start_local: '2026-04-03T10:00:00',
  end_local: '2026-04-05T18:00:00',
  photo_count: 40,
  cover_url: null,
  place_label: null,
  calendar_match: null,
  chapters: [],
  meanings: [],
  note: null,
  note_suggestion: null,
  revision: 4,
  ...over,
});

beforeEach(() => {
  getEvent.mockReset();
  patchEvent.mockReset();
  createCalendarAlbum.mockReset();
  acceptMatch.mockReset();
  rejectMatch.mockReset();
  toastStore.toasts = [];
  setScopedPrefix('/curation/projects/holiday');
});

describe('EventDetail loading', () => {
  it('has the shape of the page: the title bar, the cover, a photo grid and the note', () => {
    getEvent.mockReturnValue(new Promise(() => {}));
    const el = mountUi(EventDetail, { eventId: 'ev1' });
    expect(el.querySelector('[data-testid="title-skeleton"]')).not.toBeNull();
    expect(
      el.querySelectorAll('[data-testid="event-loading-photos"] [role="status"]'),
    ).toHaveLength(4);
  });
});

describe('EventDetail back link', () => {
  const back = (el: HTMLElement) =>
    el.querySelector<HTMLAnchorElement>('[data-testid="page-back"]');

  it('is the page header back link in every state, named for where it goes', async () => {
    let done: (e: unknown) => void = () => {};
    getEvent.mockImplementationOnce(() => new Promise((r) => (done = r)));
    const el = mountUi(EventDetail, { eventId: 'ev1' });
    expect(back(el)!.textContent!.trim()).toBe('Events and trips');
    done(event());
    await settle();
    expect(back(el)!.getAttribute('href')).toContain('/library/events');
    expect(el.querySelectorAll('[data-testid="page-back"]')).toHaveLength(1);
    expect(el.querySelector('[data-testid="events-back"]')).toBeNull();
    const failed =
      (getEvent.mockRejectedValueOnce(new Error('down')),
      mountUi(EventDetail, { eventId: 'ev2' }));
    await settle();
    expect(failed.textContent).toContain('This event did not load');
    expect(back(failed)!.textContent!.trim()).toBe('Events and trips');
  });
});

describe('EventDetail calendar entry', () => {
  const entry = (state: string) => ({
    match_id: 'm1',
    calendar_event_id: 'ce1',
    summary: 'Pancake morning',
    state,
  });

  const button = (el: HTMLElement, id: string) =>
    el.querySelector<HTMLButtonElement>(`[data-testid="${id}"]`);

  it('offers Accept and Reject for a suggested match and keeps the link to Calendars', async () => {
    getEvent.mockResolvedValue(event({ calendar_match: entry('suggested') }));
    const el = mountUi(EventDetail, { eventId: 'ev1' });
    await settle();
    expect(button(el, 'event-match-accept')).not.toBeNull();
    expect(button(el, 'event-match-reject')).not.toBeNull();
    expect(el.querySelector('[data-testid="event-match-pending"]')).toBeNull();
    expect(el.textContent).toContain('Review matches on Calendars');
  });

  it('keeps the match acts and the link to Calendars together in one row of their own', async () => {
    getEvent.mockResolvedValue(event({ calendar_match: entry('suggested') }));
    const el = mountUi(EventDetail, { eventId: 'ev1' });
    await settle();
    const acts = el.querySelector('[data-testid="event-match-acts"]')!;
    expect(acts.className).toContain('flex-wrap');
    expect(acts.querySelector('[data-testid="event-match-accept"]')).not.toBeNull();
    expect(acts.querySelector('a')!.textContent).toContain('Review matches on Calendars');
  });

  it('counts the photos of the event plainly', async () => {
    getEvent.mockResolvedValue(event());
    const el = mountUi(EventDetail, { eventId: 'ev1' });
    await settle();
    expect(el.textContent).toContain('40 photos in this event. Open one to look at it.');
  });

  it('Accept asks for the match by its id and reads the event again', async () => {
    getEvent.mockResolvedValueOnce(event({ calendar_match: entry('suggested') }));
    getEvent.mockResolvedValueOnce(event({ calendar_match: entry('accepted') }));
    acceptMatch.mockResolvedValue({});
    const el = mountUi(EventDetail, { eventId: 'ev1' });
    await settle();
    button(el, 'event-match-accept')!.click();
    await settle();
    expect(acceptMatch).toHaveBeenCalledExactlyOnceWith('m1');
    expect(rejectMatch).not.toHaveBeenCalled();
    expect(getEvent).toHaveBeenCalledTimes(2);
    expect(button(el, 'event-match-accept')).toBeNull();
    expect(button(el, 'event-match-reject')).toBeNull();
    expect(el.textContent).toContain('Accepted');
  });

  it('Reject asks for the match by its id and the match is gone after the read', async () => {
    getEvent.mockResolvedValueOnce(event({ calendar_match: entry('suggested') }));
    getEvent.mockResolvedValueOnce(event());
    rejectMatch.mockResolvedValue({});
    const el = mountUi(EventDetail, { eventId: 'ev1' });
    await settle();
    button(el, 'event-match-reject')!.click();
    await settle();
    expect(rejectMatch).toHaveBeenCalledExactlyOnceWith('m1');
    expect(acceptMatch).not.toHaveBeenCalled();
    expect(el.textContent).not.toContain('Pancake morning');
  });

  it('shows the served refusal and keeps the buttons when the answer fails', async () => {
    getEvent.mockResolvedValue(event({ calendar_match: entry('suggested') }));
    acceptMatch.mockRejectedValue(new Error('That match was already decided.'));
    const el = mountUi(EventDetail, { eventId: 'ev1' });
    await settle();
    button(el, 'event-match-accept')!.click();
    await settle();
    expect(toastStore.toasts[0]!.kind).toBe('error');
    expect(toastStore.toasts[0]!.text).toContain('already decided');
    expect(button(el, 'event-match-accept')).not.toBeNull();
  });

  it('has no buttons for an accepted match', async () => {
    getEvent.mockResolvedValue(event({ calendar_match: entry('accepted') }));
    const el = mountUi(EventDetail, { eventId: 'ev1' });
    await settle();
    expect(button(el, 'event-match-accept')).toBeNull();
    expect(button(el, 'event-match-reject')).toBeNull();
  });
});

describe('EventDetail note suggestion', () => {
  it('has a heading saying where the suggested note comes from', async () => {
    getEvent.mockResolvedValue(event({ note_suggestion: 'Bring the cake' }));
    const el = mountUi(EventDetail, { eventId: 'ev1' });
    await settle();
    const bar = el.querySelector('[data-testid="note-suggestion"]')!;
    expect(bar.textContent).toContain('From the calendar entry');
    expect(bar.textContent).toContain('Bring the cake');
  });
});

describe('EventDetail note', () => {
  it('shows the stored note and writes an edit against the revision it read', async () => {
    getEvent.mockResolvedValue(event({ note: 'Grandma came' }));
    patchEvent.mockResolvedValue(event({ note: 'Grandma came, and Ana', revision: 5 }));
    const el = mountUi(EventDetail, { eventId: 'ev1' });
    await settle();
    const area = el.querySelector<HTMLTextAreaElement>('[data-testid="note-text"]')!;
    expect(area.value).toBe('Grandma came');
    area.value = 'Grandma came, and Ana';
    area.dispatchEvent(new Event('input', { bubbles: true }));
    area.dispatchEvent(new FocusEvent('blur'));
    await settle();
    expect(patchEvent).toHaveBeenCalledExactlyOnceWith('ev1', {
      note: 'Grandma came, and Ana',
      expected_revision: 4,
    });
  });

  it('offers the served description only when there is one, and Use writes it with Undo', async () => {
    getEvent.mockResolvedValue(event({ note_suggestion: 'Dinner at six' }));
    patchEvent.mockResolvedValue(event({ note: 'Dinner at six', revision: 5 }));
    const el = mountUi(EventDetail, { eventId: 'ev1' });
    await settle();
    expect(el.querySelector('[data-testid="note-suggestion"]')!.textContent).toContain(
      'Dinner at six',
    );
    el.querySelector<HTMLButtonElement>('[data-testid="note-use-suggestion"]')!.click();
    await settle();
    expect(patchEvent).toHaveBeenCalledExactlyOnceWith('ev1', {
      note: 'Dinner at six',
      expected_revision: 4,
    });
    expect(el.querySelector('[data-testid="note-suggestion"]')).toBeNull();
    expect(toastStore.toasts[0]!.action!.label).toBe('Undo');
    toastStore.toasts[0]!.action!.run();
    await settle();
    expect(patchEvent.mock.calls[1]![1]).toEqual({ note: '', expected_revision: 5 });
  });

  it('shows no suggestion when the server serves none', async () => {
    getEvent.mockResolvedValue(event());
    const el = mountUi(EventDetail, { eventId: 'ev1' });
    await settle();
    expect(el.querySelector('[data-testid="note-suggestion"]')).toBeNull();
    expect(el.querySelector('[data-testid="note-box"]')).not.toBeNull();
  });
});

describe('EventDetail calendar entry', () => {
  const matched = {
    match_id: 'm-1',
    calendar_event_id: 'ce-1',
    summary: 'Easter weekend',
    state: 'accepted',
  };

  it('Make an album asks for the entry the event is matched with and says what was made', async () => {
    getEvent.mockResolvedValue(event({ calendar_match: matched }));
    createCalendarAlbum.mockResolvedValue({
      title: 'Easter weekend',
      smart_album_id: 'a1',
    });
    const el = mountUi(EventDetail, { eventId: 'ev1' });
    await settle();
    el.querySelector<HTMLButtonElement>('[data-testid="event-make-album"]')!.click();
    await settle();
    expect(createCalendarAlbum).toHaveBeenCalledExactlyOnceWith({
      calendar_event_id: 'ce-1',
      mode: 'sync',
    });
    expect(toastStore.toasts[0]!.text).toBe('Album "Easter weekend" made');
    expect(toastStore.toasts[0]!.action?.label).toBe('Open');
  });

  it('shows the served refusal when the album cannot be made, and has no button without a match', async () => {
    getEvent.mockResolvedValue(event({ calendar_match: matched }));
    createCalendarAlbum.mockRejectedValue(new Error('That entry has no photos yet.'));
    const el = mountUi(EventDetail, { eventId: 'ev1' });
    await settle();
    el.querySelector<HTMLButtonElement>('[data-testid="event-make-album"]')!.click();
    await settle();
    expect(toastStore.toasts[0]!.kind).toBe('error');
    getEvent.mockResolvedValue(event());
    const bare = mountUi(EventDetail, { eventId: 'ev2' });
    await settle();
    expect(bare.querySelector('[data-testid="event-make-album"]')).toBeNull();
  });
});
