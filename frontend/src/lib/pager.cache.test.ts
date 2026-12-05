import { beforeEach, describe, expect, it, vi } from 'vitest';
import { listCache } from './listCache';
import { createPager, type PageResult } from './pager.svelte';

interface Row {
  id: string;
}
const rows = (...ids: string[]): Row[] => ids.map((id) => ({ id }));
const page = (items: Row[], next: string | null, total = 9): PageResult<Row> => ({
  items,
  total,
  next_cursor: next,
});

/** A pager over a two-page list; `served` is what the server answers now. */
function setup(served: { first: Row[]; second: Row[] }, key: string | null = 'k') {
  const fetchPage = vi.fn(async (cursor: string | null) =>
    cursor === null ? page(served.first, 'c1') : page(served.second, null),
  );
  const pager = createPager<Row>({
    fetchPage,
    keyOf: (r) => r.id,
    cacheKey: () => key,
  });
  return { pager, fetchPage };
}

beforeEach(() => listCache.clear());

describe('createPager cacheKey', () => {
  it('shows what the last visit had read at once, then reads the first page again', async () => {
    const first = setup({ first: rows('a', 'b'), second: rows('c') });
    await first.pager.loadFirst();
    await first.pager.loadMore();
    first.pager.remember(310);

    const again = setup({ first: rows('a', 'b'), second: rows('c') });
    const reading = again.pager.loadFirst({ restore: true });
    // Before the server has answered: all three rows, the scroll, and the first page not read.
    expect(again.pager.items.map((r) => r.id)).toEqual(['a', 'b', 'c']);
    expect(again.pager.loaded).toBe(true);
    expect(again.pager.restoredScroll).toBe(310);
    expect(again.pager.hasMore).toBe(false);
    await reading;
    // The first page is unchanged, so the later pages the person had read stay.
    expect(again.fetchPage).toHaveBeenCalledTimes(1);
    expect(again.pager.items.map((r) => r.id)).toEqual(['a', 'b', 'c']);
  });

  it('replaces the cached rows with the served ones when the first page changed', async () => {
    const first = setup({ first: rows('a', 'b'), second: rows('c') });
    await first.pager.loadFirst();
    await first.pager.loadMore();
    first.pager.remember(310);

    const again = setup({ first: rows('z', 'a'), second: rows('c') });
    await again.pager.loadFirst({ restore: true });
    expect(again.pager.items.map((r) => r.id)).toEqual(['z', 'a']);
    expect(again.pager.hasMore).toBe(true);
    expect(again.pager.restoredScroll).toBeNull();
  });

  it('does not use the cache for a plain loadFirst (a refresh after a write)', async () => {
    const first = setup({ first: rows('a'), second: rows('c') });
    await first.pager.loadFirst();
    first.pager.remember(5);
    const again = setup({ first: rows('b'), second: rows('c') });
    const reading = again.pager.loadFirst();
    expect(again.pager.items).toEqual([]);
    await reading;
    expect(again.pager.items.map((r) => r.id)).toEqual(['b']);
  });

  it('keeps the cached rows when the background read fails, and forgets them', async () => {
    const first = setup({ first: rows('a'), second: rows('c') });
    await first.pager.loadFirst();
    first.pager.remember(5);
    const fetchPage = vi.fn(async () => {
      throw new Error('down');
    });
    const again = createPager<Row>({
      fetchPage,
      keyOf: (r) => r.id,
      cacheKey: () => 'k',
    });
    await again.loadFirst({ restore: true });
    expect(again.items.map((r) => r.id)).toEqual(['a']);
    expect(again.error).toBeNull();
    expect(listCache.get('k')).toBeUndefined();
  });

  it('keeps nothing without a key', async () => {
    const one = setup({ first: rows('a'), second: [] }, null);
    await one.pager.loadFirst();
    one.pager.remember(1);
    expect(listCache.size).toBe(0);
  });

  it('keeps the rows as they are when the person leaves, edits included', async () => {
    const one = setup({ first: rows('a', 'b'), second: [] });
    await one.pager.loadFirst();
    one.pager.items = rows('b'); // 'a' was removed optimistically
    one.pager.remember(0);
    expect(listCache.get<Row>('k')!.rows.map((r) => r.id)).toEqual(['b']);
  });
});
