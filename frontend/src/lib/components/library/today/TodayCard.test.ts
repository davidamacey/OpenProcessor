import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import type { Today } from '$contracts/ts/libraryWire';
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

const memory = (id: string, title: string) => ({
  memory_id: id,
  title,
  cover_url: '/c.jpg',
  period_start: '2021-06-10',
  period_end: '2021-06-12',
  photo_count: 40,
});

function served(over: Record<string, unknown> = {}): Today {
  return {
    memories: [
      { memory: memory('m1', 'Lisbon'), reason: '5 years ago this week' },
      { memory: memory('m2', 'Midsummer'), reason: 'A holiday this week' },
    ],
    photos: [],
    birthdays: [{ person_id: 'p1', name: 'Ana', sentence: 'Ana turns 7' }],
    album_suggestions: [
      {
        smart_album_id: 'a1',
        title: 'Easter 2026',
        start: '2026-04-03',
        end: '2026-04-06',
        photo_count: 31,
        cover_url: null,
      },
    ],
    collecting: null,
    empty_sentence: null,
    ...over,
  } as unknown as Today;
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

  it('shows the served sentence and one next step when there is nothing for today', async () => {
    getToday.mockResolvedValue(
      served({
        memories: [],
        birthdays: [],
        album_suggestions: [],
        empty_sentence: 'Nothing to remember today.',
      }),
    );
    const el = mountUi(TodayCard);
    await settle();
    const empty = el.querySelector('[data-testid="empty-state"]')!;
    expect(empty.textContent).toContain('Nothing to remember today.');
    expect(empty.querySelectorAll('a')).toHaveLength(1);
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
