import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { setScopedPrefix } from '$lib/api';
import { mountUi } from '$lib/test/mountUi';
import { stubSentinels } from '$lib/test/sentinel';
import { toastStore } from '$stores/toast.svelte';
import AlbumSuggestions from './AlbumSuggestions.svelte';

const sentinels = stubSentinels();
const getCalendarAlbums = vi.fn();
const saveCalendarAlbum = vi.fn();
const dismissCalendarAlbum = vi.fn();
vi.mock('$lib/api_libraryCalendar', () => ({
  getCalendarAlbums: (...a: unknown[]) => getCalendarAlbums(...a),
}));
vi.mock('$lib/api_libraryToday', () => ({
  saveCalendarAlbum: (...a: unknown[]) => saveCalendarAlbum(...a),
  dismissCalendarAlbum: (...a: unknown[]) => dismissCalendarAlbum(...a),
}));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};

const card = (id: string, title: string, over: Record<string, unknown> = {}) => ({
  smart_album_id: id,
  title,
  state: 'suggested',
  mode: 'sync',
  calendar_event: {
    calendar_event_id: `ce-${id}`,
    summary: title,
    start: '2026-04-03',
    end: '2026-04-06',
    all_day: true,
    event_type: 'default',
    source_title: 'Family',
  },
  photo_count: 31,
  photo_count_capped: false,
  count_unknown: false,
  cover_url: null,
  ...over,
});

const page = (albums: unknown[], next: string | null = null) => ({
  albums,
  next_cursor: next,
  total: albums.length,
  total_capped: false,
  total_unknown: false,
});

const rows = (el: HTMLElement) => el.querySelectorAll('[data-testid="suggestion-row"]');
const press = (el: HTMLElement, id: string, n = 0) =>
  el.querySelectorAll<HTMLButtonElement>(`[data-testid="${id}"]`)[n]!.click();

beforeEach(() => {
  for (const m of [getCalendarAlbums, saveCalendarAlbum, dismissCalendarAlbum])
    m.mockReset();
  toastStore.toasts = [];
  setScopedPrefix('/curation/projects/holiday');
});

describe('AlbumSuggestions', () => {
  it('shows a skeleton of its layout while the suggestions load', () => {
    getCalendarAlbums.mockReturnValue(new Promise(() => {}));
    const el = mountUi(AlbumSuggestions);
    expect(el.querySelector('[data-testid="suggestions-loading"]')).not.toBeNull();
    expect(el.querySelectorAll('[data-testid="suggestions-loading-row"]')).toHaveLength(
      3,
    );
  });

  it('renders each suggestion as the server worded it, with a capped count', async () => {
    getCalendarAlbums.mockResolvedValue(
      page([
        card('a1', 'Easter 2026'),
        card('a2', 'Midsummer', { photo_count: 10000, photo_count_capped: true }),
      ]),
    );
    const el = mountUi(AlbumSuggestions);
    await settle();
    expect(rows(el)).toHaveLength(2);
    expect(rows(el)[0]!.textContent).toContain('Easter 2026');
    expect(rows(el)[0]!.textContent).toContain('31 photos');
    expect(rows(el)[1]!.textContent).toContain('10,000+ photos');
  });

  it('shows a dash, not 0, for a count the server could not finish', async () => {
    getCalendarAlbums.mockResolvedValue(
      page([card('a1', 'Easter 2026', { photo_count: 0, count_unknown: true })]),
    );
    const el = mountUi(AlbumSuggestions);
    await settle();
    expect(rows(el)[0]!.textContent).toContain('— photos');
    expect(rows(el)[0]!.textContent).not.toContain('0 photos');
  });

  it('says why it is empty and shows the served failure with a retry', async () => {
    getCalendarAlbums.mockResolvedValueOnce(page([]));
    const el = mountUi(AlbumSuggestions);
    await settle();
    expect(el.textContent).toContain('No album suggestions');
    getCalendarAlbums.mockRejectedValueOnce(new Error('down'));
    const failed = mountUi(AlbumSuggestions);
    await settle();
    expect(failed.querySelector('[data-testid="error-state"]')).not.toBeNull();
  });

  it('Make album keeps the suggestion and removes its row; the button is busy meanwhile', async () => {
    getCalendarAlbums.mockResolvedValue(
      page([card('a1', 'Easter 2026'), card('a2', 'Midsummer')]),
    );
    let finish: (v: unknown) => void = () => {};
    saveCalendarAlbum.mockReturnValue(new Promise((r) => (finish = r)));
    const el = mountUi(AlbumSuggestions);
    await settle();
    press(el, 'suggestion-make');
    press(el, 'suggestion-make');
    await settle();
    expect(saveCalendarAlbum).toHaveBeenCalledExactlyOnceWith('a1');
    finish({});
    await settle();
    expect(rows(el)).toHaveLength(1);
    expect(toastStore.toasts[0]!.text).toBe('Album "Easter 2026" made');
  });

  it('Not now dismisses and removes the row', async () => {
    getCalendarAlbums.mockResolvedValue(page([card('a1', 'Easter 2026')]));
    dismissCalendarAlbum.mockResolvedValue({});
    const el = mountUi(AlbumSuggestions);
    await settle();
    press(el, 'suggestion-later');
    await settle();
    expect(dismissCalendarAlbum).toHaveBeenCalledExactlyOnceWith('a1');
    expect(rows(el)).toHaveLength(0);
  });

  it('keeps the row and shows the served refusal when an answer fails', async () => {
    getCalendarAlbums.mockResolvedValue(page([card('a1', 'Easter 2026')]));
    saveCalendarAlbum.mockRejectedValue(new Error('That entry is gone.'));
    const el = mountUi(AlbumSuggestions);
    await settle();
    press(el, 'suggestion-make');
    await settle();
    expect(rows(el)).toHaveLength(1);
    expect(toastStore.toasts[0]!.kind).toBe('error');
  });

  it('keeps a readable text column and lets the buttons wrap below it on a narrow screen', async () => {
    getCalendarAlbums.mockResolvedValue(page([card('a1', 'Easter 2026')]));
    const el = mountUi(AlbumSuggestions);
    await settle();
    const text = rows(el)[0]!.querySelector('p')!.parentElement!;
    expect(text.className).toContain('basis-48');
    expect(text.className).not.toContain('flex-1');
    expect(rows(el)[0]!.className).toContain('flex-wrap');
  });

  it('reads the next page by its cursor when the list nears its end, and appends it', async () => {
    getCalendarAlbums
      .mockResolvedValueOnce(page([card('a1', 'One')], 'c2'))
      .mockResolvedValueOnce(page([card('a2', 'Two')]));
    const el = mountUi(AlbumSuggestions);
    await settle();
    expect(el.querySelector('[data-testid="suggestions-more"] button')).toBeNull();
    sentinels.enter();
    await settle();
    expect(getCalendarAlbums.mock.calls[1]![0]).toBe('c2');
    expect(rows(el)).toHaveLength(2);
    expect(el.querySelector('[data-testid="suggestions-more"]')).toBeNull();
  });

  it('says how many suggestions the server holds at the foot of the list', async () => {
    getCalendarAlbums.mockResolvedValueOnce({
      ...page([card('a1', 'One')], 'c2'),
      total: 5,
    });
    const el = mountUi(AlbumSuggestions);
    await settle();
    expect(el.querySelector('[data-testid="show-more-count"]')!.textContent).toContain(
      'Showing 1 of 5 album suggestions',
    );
  });
});
