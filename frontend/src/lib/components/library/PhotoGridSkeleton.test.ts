import { describe, expect, it } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import PhotoGridSkeleton from './PhotoGridSkeleton.svelte';

describe('PhotoGridSkeleton', () => {
  it('draws month headings over rows of tiles of mixed widths, announced once', () => {
    const el = mountUi(PhotoGridSkeleton, { sections: 2 });
    expect(el.querySelectorAll('[role="status"]')).toHaveLength(1);
    expect(el.querySelectorAll('[data-testid="grid-skeleton-heading"]')).toHaveLength(2);
    const rows = el.querySelectorAll('[data-testid="grid-skeleton-row"]');
    expect(rows.length).toBeGreaterThan(2);
    const widths = new Set(
      [...rows[0]!.children].map((t) => (t as HTMLElement).style.flex),
    );
    expect(widths.size).toBeGreaterThan(1);
  });

  it('leaves the headings out for a grid that has none', () => {
    const el = mountUi(PhotoGridSkeleton, { sections: 1, headings: false });
    expect(el.querySelectorAll('[data-testid="grid-skeleton-heading"]')).toHaveLength(0);
    expect(
      el.querySelectorAll('[data-testid="grid-skeleton-row"]').length,
    ).toBeGreaterThan(0);
  });

  it('draws uniform squares with a caption strip for the trash grid', () => {
    const el = mountUi(PhotoGridSkeleton, { layout: 'squares', headings: false });
    expect(el.querySelectorAll('[data-testid="grid-skeleton-row"]')).toHaveLength(0);
    const tiles = el.querySelectorAll('[data-testid="grid-skeleton-tile"]');
    expect(tiles.length).toBeGreaterThanOrEqual(5);
    expect(el.querySelector('[data-testid="grid-skeleton-grid"]')!.className).toContain(
      'md:grid-cols-5',
    );
    expect(el.querySelectorAll('[role="status"]')).toHaveLength(1);
  });

  it('draws group cards with a count line for the duplicates grid', () => {
    const el = mountUi(PhotoGridSkeleton, { layout: 'cards', headings: false });
    const cards = el.querySelectorAll('[data-testid="grid-skeleton-tile"]');
    expect(cards.length).toBeGreaterThanOrEqual(5);
    expect(
      cards[0]!.querySelector('[data-testid="grid-skeleton-caption"]'),
    ).not.toBeNull();
  });
});
