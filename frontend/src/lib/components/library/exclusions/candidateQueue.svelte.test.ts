import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { ExclusionCandidatePhoto } from '$contracts/ts/libraryWire';
import { CursorList } from '$lib/components/library/people/cursorList.svelte';

const decide = vi.fn();
vi.mock('$lib/components/library/exclusions/exclusionActs', () => ({
  decideCandidates: (...args: unknown[]) => decide(...args),
}));
import { CandidateQueue } from '$lib/components/library/exclusions/candidateQueue.svelte';

const photo = (id: string): ExclusionCandidatePhoto => ({
  image_id: id,
  aspect: 1.5,
  thumbhash: null,
  thumbnail_url: `/t/${id}`,
  taken_local: null,
  favourite: false,
  pick: 'none',
  badges: [],
  alt: id,
  stack_size: null,
  evidence: [],
});

function queue(ids: string[]) {
  const list = new CursorList<ExclusionCandidatePhoto>(async () => ({
    items: ids.map(photo),
    next_cursor: null,
    total: ids.length,
    total_capped: false,
    total_unknown: false,
  }));
  return { list, q: new CandidateQueue(list, 'r1') };
}

beforeEach(() => decide.mockReset().mockResolvedValue(true));

describe('the candidate queue', () => {
  it('moves over the served photos without deciding any', async () => {
    const { list, q } = queue(['a', 'b', 'c']);
    await list.load();
    expect(q.current?.image_id).toBe('a');
    expect(q.canPrev).toBe(false);
    q.next();
    q.next();
    expect(q.current?.image_id).toBe('c');
    expect(q.canNext).toBe(false);
    q.next();
    expect(q.position).toBe(3);
    q.prev();
    expect(q.current?.image_id).toBe('b');
    expect(decide).not.toHaveBeenCalled();
  });

  it('decides the photo on screen against the rule and reads the queue again', async () => {
    const { list, q } = queue(['a', 'b']);
    await list.load();
    q.next();
    expect(await q.decide('released')).toBe(true);
    expect(decide).toHaveBeenCalledWith('r1', ['b'], 'released', expect.any(Function));
  });

  it('decides nothing while a decision is being written or when no photo is left', async () => {
    const { list, q } = queue([]);
    await list.load();
    expect(await q.decide('forced')).toBe(false);
    expect(decide).not.toHaveBeenCalled();
  });
});
