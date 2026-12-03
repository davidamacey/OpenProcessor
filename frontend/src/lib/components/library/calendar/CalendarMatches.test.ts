import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { setScopedPrefix } from '$lib/api';
import { mountUi } from '$lib/test/mountUi';
import { toastStore } from '$stores/toast.svelte';
import CalendarMatches from './CalendarMatches.svelte';

const getMatches = vi.fn();
const createCalendarAlbum = vi.fn();
vi.mock('$lib/api_libraryCalendar', () => ({
  getMatches: (...a: unknown[]) => getMatches(...a),
  createCalendarAlbum: (...a: unknown[]) => createCalendarAlbum(...a),
  acceptMatch: vi.fn(),
  rejectMatch: vi.fn(),
}));
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));

const DECIDED_BY = { person: 'Decided by you', auto: 'Accepted automatically' };

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};

const row = (id: string, decidedBy: string | null) => ({
  match_id: id,
  calendar_event: {
    calendar_event_id: `ce-${id}`,
    summary: 'Easter weekend',
    start: '2026-04-03',
    end: '2026-04-06',
    all_day: true,
    event_type: 'default',
    source_title: 'Family',
  },
  library_event: {
    event_id: 'ev1',
    kind: 'event',
    title: 'Easter',
    start_local: '2026-04-03T10:00:00',
    end_local: '2026-04-05T18:00:00',
    photo_count: 40,
    cover_url: null,
    place_label: null,
    calendar_match: null,
  },
  score: 0.8,
  reasons: [
    { label: 'Named in the title', value: '1 of the people named are in the photos' },
  ],
  decided_by: decidedBy,
});

beforeEach(() => {
  getMatches.mockReset();
  createCalendarAlbum.mockReset();
  toastStore.toasts = [];
  setScopedPrefix('/curation/projects/holiday');
});

describe('CalendarMatches', () => {
  it('says who decided a match in the words the server served, and shows the new reason as served', async () => {
    getMatches.mockResolvedValue({
      matches: [row('m1', 'auto'), row('m2', 'person'), row('m3', null)],
      next_cursor: null,
    });
    const el = mountUi(CalendarMatches, { decidedBy: DECIDED_BY });
    await settle();
    const said = [...el.querySelectorAll('[data-testid="match-decided-by"]')].map((n) =>
      n.textContent!.trim(),
    );
    expect(said).toEqual(['Accepted automatically', 'Decided by you']);
  });

  it('has no word of its own: a code the server gave no word for shows no badge', async () => {
    getMatches.mockResolvedValue({ matches: [row('m1', 'auto')], next_cursor: null });
    const el = mountUi(CalendarMatches, { decidedBy: {} });
    await settle();
    expect(el.querySelector('[data-testid="match-decided-by"]')).toBeNull();
    expect(el.textContent).toContain('Named in the title');
  });

  it('Make an album sends the entry and its mode, and says what was made', async () => {
    getMatches.mockResolvedValue({ matches: [row('m1', null)], next_cursor: null });
    createCalendarAlbum.mockResolvedValue({ title: 'Easter weekend' });
    const el = mountUi(CalendarMatches, { decidedBy: DECIDED_BY });
    await settle();
    el.querySelector<HTMLButtonElement>('[data-testid="match-make-album"]')!.click();
    await settle();
    expect(createCalendarAlbum).toHaveBeenCalledExactlyOnceWith({
      calendar_event_id: 'ce-m1',
      mode: 'sync',
    });
    expect(toastStore.toasts[0]!.text).toBe('Album "Easter weekend" made');
  });

  it('shows the served refusal when the album cannot be made', async () => {
    getMatches.mockResolvedValue({ matches: [row('m1', null)], next_cursor: null });
    createCalendarAlbum.mockRejectedValue(new Error('That entry has no photos yet.'));
    const el = mountUi(CalendarMatches, { decidedBy: DECIDED_BY });
    await settle();
    el.querySelector<HTMLButtonElement>('[data-testid="match-make-album"]')!.click();
    await settle();
    expect(toastStore.toasts[0]!.kind).toBe('error');
  });

  it('says how many matches the server holds beside Show more', async () => {
    getMatches.mockResolvedValue({
      matches: [row('m1', null)],
      next_cursor: 'c2',
      total: 12,
      total_capped: false,
      total_unknown: false,
    });
    const el = mountUi(CalendarMatches, { decidedBy: DECIDED_BY });
    await settle();
    expect(el.querySelector('[data-testid="show-more-count"]')!.textContent).toContain(
      'Showing 1 of 12 matches',
    );
    expect(el.querySelector('[data-testid="matches-more"]')!.textContent).toContain(
      'Show more matches',
    );
  });

  it('heads the event column of a match as the event in the library', async () => {
    getMatches.mockResolvedValue({ matches: [row('m1', null)], next_cursor: null });
    const el = mountUi(CalendarMatches, { decidedBy: DECIDED_BY });
    await settle();
    expect(el.textContent).toContain('Event in your library');
  });
});
