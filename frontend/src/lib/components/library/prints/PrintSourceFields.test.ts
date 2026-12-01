import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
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

describe('PrintSourceFields', () => {
  it('lists the served memories with their photo counts, pages by the served cursor and sets the chosen one', async () => {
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
    const select = q<HTMLSelectElement>('print-source-choice')!;
    expect([...select.options].map((o) => o.textContent!.trim())).toEqual([
      'Choose a memory',
      expect.stringContaining('Lisbon'),
    ]);
    expect(select.options[1]!.textContent).toContain('40 photos');
    q<HTMLButtonElement>('print-source-more')!.click();
    await settle();
    expect(api.listMemories.mock.calls[0]![0]).toMatchObject({ mark_seen: false });
    expect(api.listMemories.mock.calls[1]![0]).toMatchObject({
      cursor: 'c2',
      mark_seen: false,
    });
    expect(select.options).toHaveLength(3);
    select.value = 'm2';
    select.dispatchEvent(new Event('change', { bubbles: true }));
    expect(form.memoryId).toBe('m2');
    expect(q('print-source-more')).toBeNull();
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
    const select = q<HTMLSelectElement>('print-source-choice')!;
    expect(select.options[1]!.textContent).toContain('Garden (1 photo)');
    select.value = 'a1';
    select.dispatchEvent(new Event('change', { bubbles: true }));
    expect(form.albumId).toBe('a1');
    form.sourceMode = 'range';
    await settle();
    expect(q('print-range-start')).not.toBeNull();
    expect(q('print-source-choice')).toBeNull();
  });
});
