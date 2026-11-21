import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { SearchSuggest } from '$contracts/ts/libraryWire';
import { SuggestStore } from '$lib/library/suggestStore.svelte';

const answer = (...labels: string[]): SearchSuggest => ({
  items: labels.map((label) => ({
    kind: 'place',
    label,
    filter: {} as SearchSuggest['items'][number]['filter'],
  })),
});

beforeEach(() => vi.useFakeTimers());
afterEach(() => vi.useRealTimers());

describe('type-ahead suggestions', () => {
  it('waits for a pause in typing, then asks once for the last words', async () => {
    const read = vi.fn().mockResolvedValue(answer('Portugal'));
    const store = new SuggestStore(read, 200);
    store.input('p');
    store.input('po');
    store.input('por');
    expect(read).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(200);
    expect(read).toHaveBeenCalledTimes(1);
    expect(read.mock.calls[0]![0]).toBe('por');
    expect(store.items.map((i) => i.label)).toEqual(['Portugal']);
    expect(store.status).toBe('ready');
  });

  it('asks for nothing and shows nothing for blank words', async () => {
    const read = vi.fn().mockResolvedValue(answer('Portugal'));
    const store = new SuggestStore(read, 200);
    store.input('por');
    await vi.advanceTimersByTimeAsync(200);
    store.input('  ');
    await vi.advanceTimersByTimeAsync(200);
    expect(read).toHaveBeenCalledTimes(1);
    expect(store.items).toEqual([]);
    expect(store.status).toBe('idle');
  });

  it('drops the answer of words typed over', async () => {
    let first!: (a: SearchSuggest) => void;
    const read = vi
      .fn()
      .mockImplementationOnce(() => new Promise((resolve) => (first = resolve)))
      .mockResolvedValueOnce(answer('Lisbon'));
    const store = new SuggestStore(read, 100);
    store.input('por');
    await vi.advanceTimersByTimeAsync(100);
    store.input('lis');
    await vi.advanceTimersByTimeAsync(100);
    first(answer('Portugal'));
    await vi.advanceTimersByTimeAsync(0);
    expect(store.items.map((i) => i.label)).toEqual(['Lisbon']);
  });

  it('says so when the read fails, and moves a highlight through the items', async () => {
    const store = new SuggestStore(vi.fn().mockRejectedValue(new Error('x')), 50);
    store.input('por');
    await vi.advanceTimersByTimeAsync(50);
    expect(store.status).toBe('failed');

    const ok = new SuggestStore(vi.fn().mockResolvedValue(answer('A', 'B')), 50);
    ok.input('a');
    await vi.advanceTimersByTimeAsync(50);
    expect(ok.highlight).toBe(-1);
    ok.move(1);
    ok.move(1);
    ok.move(1);
    expect(ok.highlight).toBe(0);
    ok.move(-1);
    expect(ok.highlight).toBe(1);
    ok.close();
    expect(ok.items).toEqual([]);
  });
});
