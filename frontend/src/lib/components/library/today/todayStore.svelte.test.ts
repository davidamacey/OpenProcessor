import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { CalendarAlbumCard, Today } from '$contracts/ts/libraryWire';
import { setScopedPrefix } from '$lib/api';
import { toastStore } from '$stores/toast.svelte';
import { TodayStore } from './todayStore.svelte';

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

const album = (id: string): CalendarAlbumCard => ({
  smart_album_id: id,
  title: `Album ${id}`,
  state: 'suggested',
  mode: 'range',
  calendar_event: null,
  photo_count: 10,
  photo_count_capped: false,
  count_unknown: false,
  cover_url: null,
  redact: [],
  redact_pending: false,
});
const today = (): Today => ({
  day: '2026-06-12',
  memories: [],
  featured: [],
  birthdays: [],
  album_suggestions: [album('a1'), album('a2')],
  collecting: null,
});

beforeEach(() => {
  for (const m of [getToday, markMemoryOpened, saveCalendarAlbum, dismissCalendarAlbum])
    m.mockReset();
  toastStore.toasts = [];
  sessionStorage.clear();
  setScopedPrefix('/curation/projects/holiday');
});

describe('the today store', () => {
  it('reads the card and shows a failed read with its error', async () => {
    getToday.mockRejectedValueOnce(new Error('down')).mockResolvedValueOnce(today());
    const store = new TodayStore();
    await store.load();
    expect(store.status).toBe('failed');
    expect((store.error as Error).message).toBe('down');
    await store.load();
    expect(store.status).toBe('ready');
    expect(store.today!.album_suggestions).toHaveLength(2);
  });

  it('keeps the fold in the tab for this project only', async () => {
    getToday.mockResolvedValue(today());
    const a = new TodayStore();
    await a.load();
    a.toggleFold();
    expect(a.folded).toBe(true);
    const again = new TodayStore();
    await again.load();
    expect(again.folded).toBe(true);
    setScopedPrefix('/curation/projects/other');
    const other = new TodayStore();
    await other.load();
    expect(other.folded).toBe(false);
  });

  it('posts that a memory was opened and ignores a refused mark', async () => {
    markMemoryOpened.mockRejectedValueOnce(new Error('no'));
    const store = new TodayStore();
    await expect(store.opened('m1')).resolves.toBeUndefined();
    expect(markMemoryOpened).toHaveBeenCalledWith('m1');
  });

  it('takes an answered suggestion off the card, and says what happened', async () => {
    getToday.mockResolvedValue(today());
    saveCalendarAlbum.mockResolvedValue({});
    dismissCalendarAlbum.mockResolvedValue({});
    const store = new TodayStore();
    await store.load();
    await store.make('a1', 'Lisbon');
    await store.notNow('a2', 'Midsummer');
    expect(saveCalendarAlbum).toHaveBeenCalledWith('a1');
    expect(dismissCalendarAlbum).toHaveBeenCalledWith('a2');
    expect(store.today!.album_suggestions).toEqual([]);
    expect(toastStore.toasts.map((t) => t.text)).toEqual([
      'Album "Lisbon" made',
      '"Midsummer" will not be suggested again',
    ]);
  });

  it('answers a suggestion once while the answer is on its way, and keeps it on a refusal', async () => {
    getToday.mockResolvedValue(today());
    let finish: (v: unknown) => void = () => {};
    saveCalendarAlbum.mockImplementation(() => new Promise((r) => (finish = r)));
    const store = new TodayStore();
    await store.load();
    const first = store.make('a1', 'Lisbon');
    void store.make('a1', 'Lisbon');
    expect(saveCalendarAlbum).toHaveBeenCalledTimes(1);
    expect(store.answering.has('a1')).toBe(true);
    finish(new Error('x'));
    await first;
    expect(store.answering.has('a1')).toBe(false);
  });

  it('keeps the suggestion and shows the served sentence when the answer is refused', async () => {
    getToday.mockResolvedValue(today());
    saveCalendarAlbum.mockRejectedValue(new Error('This entry is gone'));
    const store = new TodayStore();
    await store.load();
    await store.make('a1', 'Lisbon');
    expect(store.today!.album_suggestions).toHaveLength(2);
    expect(toastStore.toasts[0]!.kind).toBe('error');
    expect(toastStore.toasts[0]!.text).toContain('This entry is gone');
  });
});
