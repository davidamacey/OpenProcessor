import { describe, expect, it, vi } from 'vitest';
import type { MemoryCard } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import MemoryCardView from './MemoryCard.svelte';

vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));

const card = (over: Partial<MemoryCard> = {}): MemoryCard =>
  ({
    memory_id: 'm1',
    title: 'Lisbon',
    cover_url: '/c.jpg',
    period_start: '2026-06-10',
    period_end: '2026-06-14',
    photo_count: 40,
    is_new: false,
    stage: 'ready',
    n_new_photos: 0,
    ...over,
  }) as MemoryCard;

describe('a memory card', () => {
  it('shows no mark for a ready memory with nothing new', () => {
    const el = mountUi(MemoryCardView, { memory: card() });
    expect(el.querySelector('[data-testid="memory-marks"]')).toBeNull();
  });

  it('says "Still collecting" for a draft', () => {
    const el = mountUi(MemoryCardView, { memory: card({ stage: 'draft' }) });
    expect(el.querySelector('[data-testid="memory-collecting"]')!.textContent).toContain(
      'Still collecting',
    );
  });

  it('shows the served count of new photos, singular and plural', () => {
    const three = mountUi(MemoryCardView, { memory: card({ n_new_photos: 3 }) });
    expect(
      three.querySelector('[data-testid="memory-new-photos"]')!.textContent!.trim(),
    ).toBe('3 new photos');
    const one = mountUi(MemoryCardView, { memory: card({ n_new_photos: 1 }) });
    expect(
      one.querySelector('[data-testid="memory-new-photos"]')!.textContent!.trim(),
    ).toBe('1 new photo');
  });
});
