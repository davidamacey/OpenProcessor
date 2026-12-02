import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { PrintCard, PrintProfiles, Prints } from '$contracts/ts/libraryWire';
import { PrintsList } from './printsList.svelte';

const api = { listPrints: vi.fn(), getPrintProfiles: vi.fn() };
vi.mock('$lib/api_libraryPrints', () => ({
  listPrints: (...a: unknown[]) => api.listPrints(...a),
  getPrintProfiles: (...a: unknown[]) => api.getPrintProfiles(...a),
}));

const card = (id: string): PrintCard => ({ print_id: id }) as PrintCard;
const page = (ids: string[], next: string | null): Prints => ({
  prints: ids.map(card),
  next_cursor: next,
});
const profiles = {
  kinds: [{ kind: 'book', label: 'Photo book', description: 'Pages' }],
} as PrintProfiles;

beforeEach(() => {
  api.listPrints.mockReset();
  api.getPrintProfiles.mockReset();
  api.getPrintProfiles.mockResolvedValue(profiles);
});

describe('the prints list', () => {
  it('reads the first page and the served kinds, then the next page by the served cursor', async () => {
    api.listPrints
      .mockResolvedValueOnce(page(['a', 'b'], 'c2'))
      .mockResolvedValueOnce(page(['c'], null));
    const list = new PrintsList();
    await list.open();
    expect(list.status).toBe('ready');
    expect(api.listPrints.mock.calls[0]![0]).toBeNull();
    expect(list.kinds.map((k) => k.kind)).toEqual(['book']);
    expect(list.nextCursor).toBe('c2');
    await list.more();
    expect(api.listPrints.mock.calls[1]![0]).toBe('c2');
    expect(list.cards.map((c) => c.print_id)).toEqual(['a', 'b', 'c']);
    expect(list.nextCursor).toBeNull();
  });

  it('fails as a whole when either read fails, and a second open starts clean', async () => {
    api.listPrints
      .mockRejectedValueOnce(new Error('down'))
      .mockResolvedValueOnce(page(['a'], null));
    const list = new PrintsList();
    await list.open();
    expect(list.status).toBe('failed');
    expect(list.cards).toEqual([]);
    await list.open();
    expect(list.status).toBe('ready');
    expect(list.cards).toHaveLength(1);
  });

  it('keeps what was read when a later page fails, and says so', async () => {
    api.listPrints
      .mockResolvedValueOnce(page(['a'], 'c2'))
      .mockRejectedValueOnce(new Error('down'));
    const list = new PrintsList();
    await list.open();
    await list.more();
    expect(list.cards).toHaveLength(1);
    expect(list.pagingError).toBeInstanceOf(Error);
    expect(list.status).toBe('ready');
  });
});
