import { describe, expect, it, vi } from 'vitest';
import { CursorList, type Page } from '$lib/components/library/people/cursorList.svelte';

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
