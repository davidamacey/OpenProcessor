import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import type { Memories, MemoryCard } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import MemoriesHome from './MemoriesHome.svelte';

vi.mock('$app/state', async () => await import('$lib/test/pageState.svelte'));
vi.mock('$app/navigation', () => ({ goto: vi.fn() }));
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));

const listMemories = vi.fn();
const getFeatured = vi.fn();
vi.mock('$lib/api_libraryMemories', () => ({
  listMemories: (...a: unknown[]) => listMemories(...a),
  getFeatured: (...a: unknown[]) => getFeatured(...a),
}));

const settle = async () => {
  await new Promise((r) => setTimeout(r, 0));
  flushSync();
};
const card = (id: string, stage: 'final' | 'draft' = 'final'): MemoryCard =>
  ({
    memory_id: id,
    kind: 'trip',
    title: `Memory ${id}`,
    subtitle: null,
    cover_url: null,
    period_start: '2021-06-10',
    period_end: '2021-06-12',
    photo_count: 4,
    state: 'suggested',
    is_new: false,
    stage,
    n_new_photos: 0,
  }) as unknown as MemoryCard;
const page = (cards: MemoryCard[], over: Partial<Memories> = {}): Memories => ({
  memories: cards,
  kinds: [],
  next_cursor: null,
  total: cards.length,
  total_capped: false,
  total_unknown: false,
  ...over,
});
/** The list answers by stage: drafts for `draft`, the ready ones otherwise. */
function serve(ready: Memories | Error, drafts: Memories | Error): void {
  listMemories.mockImplementation(async (q: { stage: string | null }) => {
    const r = q.stage === 'draft' ? drafts : ready;
    if (r instanceof Error) throw r;
    return r;
  });
}

beforeEach(() => {
  listMemories.mockReset();
  getFeatured.mockReset().mockResolvedValue({ photos: [] });
});

describe('MemoriesHome', () => {
  it('says how much of the list is on screen next to Show more memories', async () => {
    serve(page([card('a'), card('b')], { next_cursor: 'c2', total: 268 }), page([]));
    const el = mountUi(MemoriesHome);
    await settle();
    expect(el.querySelector('[data-testid="show-more-count"]')!.textContent).toBe(
      'Showing 2 of 268 memories',
    );
    expect(el.querySelector('[data-testid="more-memories"]')!.textContent).toContain(
      'Show more memories',
    );
  });

  it('gives the list a heading when memories still collecting come first', async () => {
    serve(page([card('a')]), page([card('d', 'draft')]));
    const el = mountUi(MemoriesHome);
    await settle();
    const headings = [...el.querySelectorAll('h2')].map((h) => h.textContent);
    expect(headings).toEqual(['Still collecting', 'Suggested']);
  });

  it('shows one error box when both reads fail', async () => {
    serve(new Error('down'), new Error('down'));
    const el = mountUi(MemoriesHome);
    await settle();
    expect(el.querySelectorAll('[role="alert"]')).toHaveLength(1);
    expect(el.textContent).toContain('Your memories did not load');
  });
});
