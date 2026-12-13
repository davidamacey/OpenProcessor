import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import type { MemoryCard, Today, TodayMemory } from '$contracts/ts/libraryWire';
import { setScopedPrefix } from '$lib/api';
import { mountUi } from '$lib/test/mountUi';
import TodayCard from './TodayCard.svelte';

const getToday = vi.fn();
const markMemoryOpened = vi.fn();
const saveCalendarAlbum = vi.fn();
const dismissCalendarAlbum = vi.fn();
vi.mock('$lib/api_libraryToday', () => ({
  getToday: (...a: unknown[]) => getToday(...a),
  markMemoryOpened: (...a: unknown[]) => markMemoryOpened(...a),
  saveCalendarAlbum: (...a: unknown[]) => saveCalendarAlbum(...a),
  dismissCalendarAlbum: (...a: unknown[]) => dismissCalendarAlbum(...a),
}));
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};

const memory = (id: string, title: string): MemoryCard => ({
  memory_id: id,
  kind: 'trip',
  recurring: false,
  title_is_date: false,
  title,
  subtitle: null,
  cover_url: '/c.jpg',
  redact: [],
  redact_pending: false,
  period_start: '2021-06-10',
  period_end: '2021-06-12',
  photo_count: 40,
  state: 'saved',
  is_new: false,
  mood: null,
  stage: 'final',
  n_new_photos: 0,
  surfaced: null,
});

const reasoned = (m: MemoryCard, reason: string): TodayMemory => ({
  memory: m,
  reason_kind: 'anniversary',
  reason,
  years: 5,
});

function served(over: Partial<Today> = {}): Today {
  return {
    day: '2026-06-12',
    memories: [
      reasoned(memory('m1', 'Lisbon'), '5 years ago this week'),
      reasoned(memory('m2', 'Midsummer'), 'A holiday this week'),
    ],
    featured: [],
    birthdays: [{ person_id: 'p1', name: 'Ana', turns: 7, label: 'Ana turns 7' }],
    album_suggestions: [
      {
        smart_album_id: 'a1',
        title: 'Easter 2026',
        state: 'suggested',
        mode: 'range',
        calendar_event: null,
        photo_count: 31,
        photo_count_capped: false,
        count_unknown: false,
        cover_url: null,
        redact: [],
        redact_pending: false,
      },
    ],
    collecting: null,
    ...over,
  };
}

beforeEach(() => {
  for (const m of [getToday, markMemoryOpened, saveCalendarAlbum, dismissCalendarAlbum])
    m.mockReset();
  sessionStorage.clear();
  setScopedPrefix('/curation/projects/holiday');
});

describe('TodayCard', () => {
  it('shows a skeleton of its layout while the card loads', () => {
    getToday.mockReturnValue(new Promise(() => {}));
    const el = mountUi(TodayCard);
    expect(el.querySelector('[data-testid="today-loading"]')).not.toBeNull();
  });

  it('renders the served reasons, birthdays and suggestions as given', async () => {
    getToday.mockResolvedValue(served());
    const el = mountUi(TodayCard);
    await settle();
    const reasons = [...el.querySelectorAll('[data-testid="today-reason"]')].map(
      (n) => n.textContent,
    );
    expect(reasons).toEqual(['5 years ago this week', 'A holiday this week']);
    expect(el.querySelector('[data-testid="today-birthdays"]')!.textContent).toContain(
      'Ana turns 7',
    );
    expect(el.querySelector('[data-testid="today-album"]')!.textContent).toContain(
      '31 photos',
    );
  });

  it('posts that a memory was opened when its link is followed', async () => {
    getToday.mockResolvedValue(served());
    markMemoryOpened.mockResolvedValue(undefined);
    const el = mountUi(TodayCard);
    await settle();
    const link = el.querySelector<HTMLAnchorElement>('[data-testid="today-memory"]')!;
    link.addEventListener('click', (e) => e.preventDefault());
    link.click();
    expect(markMemoryOpened).toHaveBeenCalledWith('m1');
  });

  it('makes an album and takes the suggestion off the card', async () => {
    getToday.mockResolvedValue(served());
    saveCalendarAlbum.mockResolvedValue({});
    const el = mountUi(TodayCard);
    await settle();
    el.querySelector<HTMLButtonElement>('[data-testid="today-album-make"]')!.click();
    await settle();
    expect(saveCalendarAlbum).toHaveBeenCalledWith('a1');
    expect(el.querySelector('[data-testid="today-album"]')).toBeNull();
  });

  it('says "Still collecting" for a draft, with its title as a link', async () => {
    getToday.mockResolvedValue(served({ collecting: memory('d1', 'Porto') }));
    const el = mountUi(TodayCard);
    await settle();
    const line = el.querySelector('[data-testid="today-collecting"]')!;
    expect(line.textContent).toContain('Still collecting');
    expect(line.querySelector('a')!.textContent).toBe('Porto');
  });

  it('leaves the screen when there is nothing for today', async () => {
    getToday.mockResolvedValue(
      served({ memories: [], birthdays: [], album_suggestions: [] }),
    );
    const el = mountUi(TodayCard);
    await settle();
    expect(el.querySelector('[data-testid="today-card"]')).toBeNull();
  });

  it('lays the memories out by the room they have, not three to a row at tablet width', async () => {
    getToday.mockResolvedValue(served());
    const el = mountUi(TodayCard);
    expect(el.querySelector('[data-testid="today-loading"] .auto-grid')).not.toBeNull();
    await settle();
    const list = el.querySelector('[data-testid="today-memories"]')!;
    expect(list.className).toContain('auto-grid');
    expect(list.className).not.toContain('grid-cols-3');
  });

  it('the loading state has the shape of the card: memory rows with a cover, then the strip', () => {
    getToday.mockReturnValue(new Promise(() => {}));
    const el = mountUi(TodayCard);
    expect(el.querySelectorAll('[data-testid="today-loading-memory"]')).toHaveLength(3);
    expect(
      el.querySelector('[data-testid="today-loading-memory"] .size-16'),
    ).not.toBeNull();
    expect(el.querySelector('[data-testid="today-loading-strip"]')).not.toBeNull();
  });

  it('a birthday link is a 24 px target, 44 px on touch', async () => {
    getToday.mockResolvedValue(served());
    const el = mountUi(TodayCard);
    await settle();
    const link = el.querySelector('[data-testid="today-birthdays"] a')!;
    expect(link.className).toContain('min-h-6');
    expect(link.className).toContain('touch:min-h-11');
  });

  it('names the series in the accessible name of Make album and Not now', async () => {
    getToday.mockResolvedValue(served());
    const el = mountUi(TodayCard);
    await settle();
    expect(
      el.querySelector('[data-testid="today-album-make"]')!.getAttribute('aria-label'),
    ).toBe('Make album Easter 2026');
    expect(
      el.querySelector('[data-testid="today-album-later"]')!.getAttribute('aria-label'),
    ).toBe('Not now: Easter 2026');
  });

  it('shows the failure with a retry that reads again', async () => {
    getToday.mockRejectedValueOnce(new Error('down')).mockResolvedValueOnce(served());
    const el = mountUi(TodayCard);
    await settle();
    expect(el.textContent).toContain('Today did not load');
    [...el.querySelectorAll('button')]
      .find((b) => b.textContent!.includes('Retry'))!
      .click();
    await settle();
    expect(el.querySelector('[data-testid="today-memories"]')).not.toBeNull();
  });

  it('folds the body and keeps the fold for the next visit', async () => {
    getToday.mockResolvedValue(served());
    const el = mountUi(TodayCard);
    await settle();
    el.querySelector<HTMLButtonElement>('[data-testid="today-fold"]')!.click();
    flushSync();
    expect(el.querySelector<HTMLElement>('#today-body')!.hidden).toBe(true);
    expect(
      el.querySelector('[data-testid="today-fold"]')!.getAttribute('aria-expanded'),
    ).toBe('false');
    const again = mountUi(TodayCard);
    await settle();
    expect(again.querySelector<HTMLElement>('#today-body')!.hidden).toBe(true);
  });
});
