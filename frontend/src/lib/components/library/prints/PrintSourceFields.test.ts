import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import { stubSentinels } from '$lib/test/sentinel';
import type { PrintProfiles } from '$contracts/ts/libraryWire';
import PrintSourceFields from './PrintSourceFields.svelte';
import { PrintCreateForm } from './printCreateForm.svelte';

const api = { listMemories: vi.fn(), listAlbums: vi.fn() };
vi.mock('$lib/api_libraryMemories', () => ({
  listMemories: (...a: unknown[]) => api.listMemories(...a),
}));
vi.mock('$lib/api_libraryCollections', () => ({
  listAlbums: (...a: unknown[]) => api.listAlbums(...a),
}));

const sentinels = stubSentinels();
const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const q = <T extends HTMLElement>(testid: string) =>
  document.querySelector<T>(`[data-testid="${testid}"]`);
const profiles = {
  kinds: [{ kind: 'book', label: 'Photo book', description: '' }],
  profiles: [],
  page_sizes: [],
  print_sizes: [],
  default_profile_id: '',
  default_page_size_id: '',
} as PrintProfiles;
const memoryCard = (id: string, title: string) => ({
  memory_id: id,
  title,
  period_start: '2026-06-10',
  period_end: '2026-06-14',
  photo_count: 40,
});

beforeEach(() => {
  api.listMemories.mockReset();
  api.listAlbums.mockReset();
});

const input = () => q<HTMLInputElement>('print-source-choice-input')!;
const options = () =>
  [...document.querySelectorAll('[data-testid="print-source-choice-option"]')].map((o) =>
    o.textContent!.trim(),
  );
const key = (k: string) => {
  input().dispatchEvent(new KeyboardEvent('keydown', { key: k, bubbles: true }));
  flushSync();
};

describe('PrintSourceFields', () => {
  it('lists the served memories, reads the next page when the end of the list scrolls into view and sets the chosen one', async () => {
    api.listMemories
      .mockResolvedValueOnce({
        memories: [memoryCard('m1', 'Lisbon')],
        next_cursor: 'c2',
      })
      .mockResolvedValueOnce({
        memories: [memoryCard('m2', 'Porto')],
        next_cursor: null,
      });
    const form = new PrintCreateForm(profiles, {
      kind: 'book',
      source: null,
      year: 2027,
    });
    mountUi(PrintSourceFields, { form });
    await settle();
    expect(input().getAttribute('role')).toBe('combobox');
    input().focus();
    flushSync();
    expect(input().getAttribute('aria-expanded')).toBe('true');
    expect(options()).toEqual(['Choose a memory', expect.stringContaining('Lisbon')]);
    expect(options()[1]).toContain('40 photos');
    expect(q('print-source-more')).toBeNull();
    sentinels.enter();
    await settle();
    expect(api.listMemories.mock.calls[0]![0]).toMatchObject({ mark_seen: false });
    expect(api.listMemories.mock.calls[1]![0]).toMatchObject({
      cursor: 'c2',
      mark_seen: false,
    });
    expect(options()).toHaveLength(3);
    key('ArrowDown');
    key('ArrowDown');
    key('Enter');
    expect(form.memoryId).toBe('m2');
    expect(input().value).toContain('Porto');
    expect(input().getAttribute('aria-expanded')).toBe('false');
  });

  it('asks the server for what is typed, after a pause, and lists what it serves', async () => {
    api.listAlbums
      .mockResolvedValueOnce({
        albums: [{ album_id: 'a1', title: 'Garden', member_count: 3 }],
        next_cursor: null,
      })
      .mockResolvedValueOnce({
        albums: [{ album_id: 'a2', title: 'Harbour', member_count: 2 }],
        next_cursor: null,
      });
    api.listMemories.mockResolvedValue({ memories: [], next_cursor: null });
    const form = new PrintCreateForm(profiles, {
      kind: 'book',
      source: null,
      year: 2027,
    });
    mountUi(PrintSourceFields, { form });
    await settle();
    form.sourceMode = 'album';
    await settle();
    input().focus();
    input().value = 'harb';
    input().dispatchEvent(new Event('input', { bubbles: true }));
    flushSync();
    expect(api.listAlbums).toHaveBeenCalledTimes(1);
    await new Promise((r) => setTimeout(r, 300));
    await settle();
    expect(api.listAlbums).toHaveBeenCalledTimes(2);
    expect(api.listAlbums.mock.calls[1][0]).toBeNull();
    expect(api.listAlbums.mock.calls[1][2]).toBe('harb');
    expect(options()).toEqual([expect.stringContaining('Harbour')]);
    key('Enter');
    expect(form.albumId).toBe('a2');
    expect(input().value).toContain('Harbour');
  });

  it('Escape closes the list without choosing, and the first row clears the choice', async () => {
    api.listMemories.mockResolvedValue({
      memories: [memoryCard('m1', 'Lisbon')],
      next_cursor: null,
    });
    const form = new PrintCreateForm(profiles, {
      kind: 'book',
      source: null,
      year: 2027,
    });
    form.memoryId = 'm1';
    mountUi(PrintSourceFields, { form });
    await settle();
    input().focus();
    flushSync();
    key('Escape');
    expect(input().getAttribute('aria-expanded')).toBe('false');
    expect(form.memoryId).toBe('m1');
    key('ArrowDown');
    key('ArrowUp');
    key('Enter');
    expect(form.memoryId).toBeNull();
  });

  it('reads the albums when "An album" is chosen, and shows the dates for a range', async () => {
    api.listMemories.mockResolvedValue({ memories: [], next_cursor: null });
    api.listAlbums.mockResolvedValue({
      albums: [{ album_id: 'a1', title: 'Garden', member_count: 1 }],
      next_cursor: null,
    });
    const form = new PrintCreateForm(profiles, {
      kind: 'book',
      source: null,
      year: 2027,
    });
    mountUi(PrintSourceFields, { form });
    await settle();
    form.sourceMode = 'album';
    await settle();
    input().focus();
    flushSync();
    expect(options()[1]).toContain('Garden (1 photo)');
    key('ArrowDown');
    key('Enter');
    expect(form.albumId).toBe('a1');
    form.sourceMode = 'range';
    await settle();
    expect(q('print-range-start')).not.toBeNull();
    expect(q('print-source-choice-input')).toBeNull();
  });
});
