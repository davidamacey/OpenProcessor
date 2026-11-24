import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { Memories, MemoryCard } from '$contracts/ts/libraryWire';
import { MemoriesList } from './memoriesList.svelte';

const listMemories = vi.fn();
vi.mock('$lib/api_libraryMemories', () => ({
  listMemories: (...args: unknown[]) => listMemories(...args),
}));

const card = (id: string): MemoryCard => ({ memory_id: id }) as MemoryCard;
const page = (ids: string[], next: string | null): Memories =>
  ({ memories: ids.map(card), next_cursor: next }) as Memories;

beforeEach(() => listMemories.mockReset());

describe('the memories list', () => {
  it('reads the first page of a state, then the next by the served cursor', async () => {
    listMemories
      .mockResolvedValueOnce(page(['a', 'b'], 'c2'))
      .mockResolvedValueOnce(page(['c'], null));
    const list = new MemoriesList();
    await list.open('saved');
    expect(list.status).toBe('ready');
    expect(listMemories.mock.calls[0]![0]).toEqual({ state: 'saved', cursor: null });
    expect(list.nextCursor).toBe('c2');
    await list.more();
    expect(listMemories.mock.calls[1]![0]).toEqual({ state: 'saved', cursor: 'c2' });
    expect(list.cards.map((c) => c.memory_id)).toEqual(['a', 'b', 'c']);
    expect(list.nextCursor).toBeNull();
  });

  it('shows a failed read with its error and clears it on the next open', async () => {
    listMemories
      .mockRejectedValueOnce(new Error('down'))
      .mockResolvedValueOnce(page([], null));
    const list = new MemoriesList();
    await list.open(null);
    expect(list.status).toBe('failed');
    expect((list.error as Error).message).toBe('down');
    await list.open(null);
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
    const slow = list.open('suggested');
    await list.open('saved');
    release(page(['old'], null));
    await slow;
    expect(list.cards.map((c) => c.memory_id)).toEqual(['new']);
  });
});
