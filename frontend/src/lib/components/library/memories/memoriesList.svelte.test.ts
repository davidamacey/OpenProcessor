import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { Memories, MemoryCard } from '$contracts/ts/libraryWire';
import { MemoriesList } from './memoriesList.svelte';

const listMemories = vi.fn();
vi.mock('$lib/api_libraryMemories', () => ({
  listMemories: (...args: unknown[]) => listMemories(...args),
}));

const card = (id: string): MemoryCard => ({ memory_id: id }) as MemoryCard;
const page = (ids: string[], next: string | null, kinds: unknown[] = []): Memories =>
  ({ memories: ids.map(card), next_cursor: next, kinds }) as Memories;
const only = (state: string | null) => ({ state, kind: null, stage: null });

beforeEach(() => listMemories.mockReset());

describe('the memories list', () => {
  it('reads the first page of a state, then the next by the served cursor', async () => {
    listMemories
      .mockResolvedValueOnce(page(['a', 'b'], 'c2'))
      .mockResolvedValueOnce(page(['c'], null));
    const list = new MemoriesList();
    await list.open(only('saved'));
    expect(list.status).toBe('ready');
    expect(listMemories.mock.calls[0]![0]).toEqual({
      state: 'saved',
      kind: null,
      stage: null,
      cursor: null,
    });
    expect(list.nextCursor).toBe('c2');
    await list.more();
    expect(listMemories.mock.calls[1]![0]).toEqual({
      state: 'saved',
      kind: null,
      stage: null,
      cursor: 'c2',
    });
    expect(list.cards.map((c) => c.memory_id)).toEqual(['a', 'b', 'c']);
    expect(list.nextCursor).toBeNull();
  });

  it('shows a failed read with its error and clears it on the next open', async () => {
    listMemories
      .mockRejectedValueOnce(new Error('down'))
      .mockResolvedValueOnce(page([], null));
    const list = new MemoriesList();
    await list.open(only(null));
    expect(list.status).toBe('failed');
    expect((list.error as Error).message).toBe('down');
    await list.open(only(null));
    expect(list.status).toBe('ready');
  });

  it('drops a slow answer for the state it left', async () => {
    let release: (p: Memories) => void = () => {};
    listMemories
      .mockImplementationOnce(
        (_q: unknown, signal: AbortSignal) =>
          new Promise<Memories>((resolve, reject) => {
            release = resolve;
            signal.addEventListener('abort', () =>
              reject(new DOMException('x', 'AbortError')),
            );
          }),
      )
      .mockResolvedValueOnce(page(['new'], null));
    const list = new MemoriesList();
    const slow = list.open(only('suggested'));
    await list.open(only('saved'));
    release(page(['old'], null));
    await slow;
    expect(list.cards.map((c) => c.memory_id)).toEqual(['new']);
  });

  it('sends the kind and the stage with every page and keeps the served kinds', async () => {
    const kinds = [{ kind: 'trip', label: 'Trips', count: 3 }];
    listMemories
      .mockResolvedValueOnce(page(['a'], 'c2', kinds))
      .mockResolvedValueOnce(page(['b'], null, kinds));
    const list = new MemoriesList();
    await list.open({ state: 'suggested', kind: 'trip', stage: 'draft' });
    await list.more();
    for (const [query] of listMemories.mock.calls)
      expect(query).toMatchObject({ kind: 'trip', stage: 'draft', state: 'suggested' });
    expect(list.kinds).toEqual(kinds);
  });
});
