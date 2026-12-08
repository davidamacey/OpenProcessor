import { beforeEach, describe, expect, it, vi } from 'vitest';
import { listCache } from '$lib/listCache';
import {
  CursorList,
  type Page,
  type ReadPage,
} from '$lib/components/library/people/cursorList.svelte';

const page = (items: string[], next: string | null, total = 5): Page<string> => ({
  items,
  next_cursor: next,
  total,
  total_capped: false,
  total_unknown: false,
});

describe('CursorList', () => {
  it('reads the first page with no cursor and keeps the served order and total', async () => {
    const read = vi.fn().mockResolvedValue(page(['b', 'a'], null, 2));
    const list = new CursorList<string>(read);
    await list.load();
    expect(read.mock.calls[0]![0]).toBeNull();
    expect(list.items).toEqual(['b', 'a']);
    expect(list.total).toBe(2);
    expect(list.status).toBe('ready');
  });

  it('appends the next page by its cursor, and stops at the end', async () => {
    const read = vi
      .fn()
      .mockResolvedValueOnce(page(['a'], 'c1'))
      .mockResolvedValueOnce(page(['b'], null));
    const list = new CursorList<string>(read);
    await list.load();
    await list.more();
    expect(read.mock.calls[1]![0]).toBe('c1');
    expect(list.items).toEqual(['a', 'b']);
    await list.more();
    expect(read).toHaveBeenCalledTimes(2);
  });

  it('is failed when the first page cannot be read; a failed next page keeps the items', async () => {
    const read = vi.fn().mockRejectedValueOnce(new Error('down'));
    const list = new CursorList<string>(read);
    await list.load();
    expect(list.status).toBe('failed');
    expect((list.error as Error).message).toBe('down');

    read
      .mockResolvedValueOnce(page(['a'], 'c1'))
      .mockRejectedValueOnce(new Error('slow'));
    await list.load();
    await list.more();
    expect(list.status).toBe('ready');
    expect(list.items).toEqual(['a']);
    expect((list.moreError as Error).message).toBe('slow');
  });

  it('keeps the items on screen while a quiet read is on its way', async () => {
    const read = vi.fn().mockResolvedValueOnce(page(['a'], null));
    const list = new CursorList<string>(read);
    await list.load();
    let release: (p: Page<string>) => void = () => {};
    read.mockReturnValueOnce(new Promise((r) => (release = r)));
    const reading = list.load(true);
    expect(list.status).toBe('ready');
    expect(list.items).toEqual(['a']);
    release(page(['z'], null));
    await reading;
    expect(list.items).toEqual(['z']);
  });
});

describe('CursorList kept for Back', () => {
  const kept = (read: ReadPage<string>) => new CursorList<string>(read, () => 'people|k');
  beforeEach(() => listCache.clear());

  it('shows the rows and scroll the last visit left at once, then reads the first page', async () => {
    const first = kept(
      vi
        .fn()
        .mockResolvedValueOnce(page(['a', 'b'], 'c1'))
        .mockResolvedValueOnce(page(['c'], null)),
    );
    await first.load();
    await first.more();
    first.remember(480);

    const read = vi.fn().mockResolvedValue(page(['a', 'b'], 'c1'));
    const again = kept(read);
    const reading = again.restore();
    expect(again.status).toBe('ready');
    expect(again.items).toEqual(['a', 'b', 'c']);
    expect(again.restoredScroll).toBe(480);
    expect(again.nextCursor).toBeNull();
    await reading;
    // The first page is unchanged: the later pages the person had read stay.
    expect(read).toHaveBeenCalledTimes(1);
    expect(again.items).toEqual(['a', 'b', 'c']);
  });

  it('shows the served rows when the first page changed', async () => {
    const first = kept(vi.fn().mockResolvedValue(page(['a', 'b'], 'c1')));
    await first.load();
    first.remember(480);
    const again = kept(vi.fn().mockResolvedValue(page(['z', 'a'], 'c9')));
    await again.restore();
    expect(again.items).toEqual(['z', 'a']);
    expect(again.nextCursor).toBe('c9');
    expect(again.restoredScroll).toBeNull();
  });

  it('keeps the shown rows when the background read fails', async () => {
    const first = kept(vi.fn().mockResolvedValue(page(['a'], null, 1)));
    await first.load();
    first.remember(10);
    const again = kept(vi.fn().mockRejectedValue(new Error('down')));
    await again.restore();
    expect(again.items).toEqual(['a']);
    expect(again.status).toBe('ready');
  });

  it('reads the first page as usual when nothing is kept, and keeps nothing without a key', async () => {
    const read = vi.fn().mockResolvedValue(page(['a'], null, 1));
    const list = kept(read);
    await list.restore();
    expect(list.items).toEqual(['a']);
    const plain = new CursorList<string>(read);
    await plain.load();
    plain.remember(5);
    expect(listCache.size).toBe(0);
  });

  it('withdraws rows at once, keeps the next cursor, and puts them back where they were', async () => {
    const read = vi.fn().mockResolvedValue(page(['a', 'b', 'c', 'd'], 'c1', 40));
    const list = new CursorList<string>(read);
    await list.load();
    const back = list.withdraw((id) => id === 'b' || id === 'd', 12);
    expect(list.items).toEqual(['a', 'c']);
    expect(list.total).toBe(28);
    expect(list.nextCursor).toBe('c1');
    read.mockResolvedValueOnce(page(['e'], null, 28));
    await list.more();
    back();
    expect(list.items).toEqual(['a', 'b', 'c', 'd', 'e']);
    expect(list.total).toBe(40);
  });

  it('changes the rows a match names at once, and changes them back', async () => {
    const read = vi.fn().mockResolvedValue(page(['a', 'b', 'c'], null, 3));
    const list = new CursorList<string>(read);
    await list.load();
    const back = list.patch(
      (id) => id !== 'b',
      (id) => id.toUpperCase(),
    );
    expect(list.items).toEqual(['A', 'b', 'C']);
    expect(list.total).toBe(3);
    back();
    expect(list.items).toEqual(['a', 'b', 'c']);
  });
});
