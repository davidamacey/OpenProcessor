import { afterEach, describe, expect, it, vi } from 'vitest';
import type { FaceCard } from '$contracts/ts/libraryWire';

vi.mock('$lib/components/library/people/peopleActs', () => ({ judgeFaces: vi.fn() }));
import { CursorList } from '$lib/components/library/people/cursorList.svelte';
import { judgeFaces } from '$lib/components/library/people/peopleActs';
import { SuggestionQueue } from '$lib/components/library/people/suggestionQueue.svelte';

const face = (id: string) => ({
  face_id: id,
  image_id: `img-${id}`,
  thumbnail_url: `/f/${id}`,
  score: 0.8,
  state: 'suggested',
  quality: 0.9,
});
const page = (ids: string[], next: string | null = null) => ({
  next_cursor: next,
  total: ids.length,
  total_capped: false,
  total_unknown: false,
  items: ids.map(face),
});

afterEach(() => vi.mocked(judgeFaces).mockReset());

async function queue(pages: ReturnType<typeof page>[]) {
  const read = vi.fn();
  for (const p of pages) read.mockResolvedValueOnce(p);
  const list = new CursorList<FaceCard>(read);
  await list.load();
  return { q: new SuggestionQueue(list, 'p1', () => 'Ana'), read };
}

describe('SuggestionQueue', () => {
  it('shows the closest face first and moves on and back without a verdict', async () => {
    const { q } = await queue([page(['a', 'b', 'c'])]);
    expect(q.current?.face_id).toBe('a');
    q.next();
    q.next();
    expect(q.current?.face_id).toBe('c');
    expect(q.canNext).toBe(false);
    q.next();
    expect(q.current?.face_id).toBe('c');
    q.prev();
    expect(q.current?.face_id).toBe('b');
    expect(judgeFaces).not.toHaveBeenCalled();
  });

  it('sends the verdict for the face on screen and reads the queue again in place', async () => {
    const { q, read } = await queue([page(['a', 'b', 'c']), page(['a', 'c'])]);
    q.next();
    vi.mocked(judgeFaces).mockImplementation(async (_v, _p, _n, _ids, onchanged) => {
      onchanged();
      return true;
    });
    expect(await q.judge('reject')).toBe(true);
    expect(judgeFaces).toHaveBeenCalledWith(
      'reject',
      'p1',
      'Ana',
      ['b'],
      expect.any(Function),
    );
    await vi.waitFor(() => expect(read).toHaveBeenCalledTimes(2));
    await vi.waitFor(() => expect(q.list.items).toHaveLength(2));
    expect(q.current?.face_id).toBe('c');
  });

  it('stays on the last face when the faces after it are judged away', async () => {
    const { q } = await queue([page(['a', 'b']), page(['a'])]);
    q.next();
    vi.mocked(judgeFaces).mockImplementation(async (_v, _p, _n, _ids, onchanged) => {
      onchanged();
      return true;
    });
    await q.judge('confirm');
    await vi.waitFor(() => expect(q.list.items).toHaveLength(1));
    expect(q.current?.face_id).toBe('a');
  });

  it('judges nothing when the queue is empty', async () => {
    const { q } = await queue([page([])]);
    expect(q.current).toBeNull();
    expect(await q.judge('confirm')).toBe(false);
    expect(judgeFaces).not.toHaveBeenCalled();
  });

  it('reads the next page when the queue runs short', async () => {
    const { q, read } = await queue([page(['a', 'b'], 'c1'), page(['c'])]);
    q.next();
    await vi.waitFor(() => expect(read).toHaveBeenCalledTimes(2));
    expect(read.mock.calls[1]![0]).toBe('c1');
  });
});
