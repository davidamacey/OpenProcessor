import { describe, expect, it, vi } from 'vitest';
import type { CleanupCategory as Wire } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import CleanupCategory from './CleanupCategory.svelte';

vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));
vi.mock('$lib/projectPaths', () => ({
  projectHref: (path: string) => `/p/holiday${path}`,
}));

const wire = (over: Partial<Wire> = {}): Wire => ({
  kind: 'blurry',
  title: 'Blurry photos',
  count: 1204,
  count_capped: false,
  count_unknown: false,
  bytes: 5 * 1000 ** 3,
  bytes_freed: 3 * 1000 ** 3,
  bytes_moved: 2 * 1000 ** 3,
  sentence: 'Emptying the trash frees 3.0 GB; 2.0 GB sit on your folders and only move.',
  filter: {
    class_name: null,
    collapse_stacks: null,
    quality: 'low',
  } as Wire['filter'],
  ...over,
});

describe('CleanupCategory', () => {
  it('shows the served title, count, sizes and sentence as given', () => {
    const el = mountUi(CleanupCategory, {
      category: wire(),
      onfiles: vi.fn(),
      onmerge: vi.fn(),
    });
    expect(el.querySelector('h2')!.textContent).toBe('Blurry photos');
    expect(el.querySelector('[data-testid="category-count"]')!.textContent).toBe('1,204');
    expect(el.querySelector('[data-testid="category-bytes"]')!.textContent).toContain(
      '5.0 GB',
    );
    expect(el.querySelector('[data-testid="category-sentence"]')!.textContent).toBe(
      'Emptying the trash frees 3.0 GB; 2.0 GB sit on your folders and only move.',
    );
    expect(el.querySelector('a')!.getAttribute('href')).toBe(
      '/p/holiday/library?quality=low',
    );
  });

  it('says the trash sentence once, in the served words, and never the word Holds', () => {
    const el = mountUi(CleanupCategory, {
      category: wire(),
      onfiles: vi.fn(),
      onmerge: vi.fn(),
    });
    expect(el.textContent).not.toContain('Holds');
    expect(el.textContent!.match(/Emptying the trash frees/g)).toHaveLength(1);
  });

  it('shows no size line on a card with nothing in it', () => {
    const el = mountUi(CleanupCategory, {
      category: wire({ count: 0, bytes: 0, bytes_freed: 0, bytes_moved: 0 }),
      onfiles: vi.fn(),
      onmerge: vi.fn(),
    });
    expect(el.querySelector('[data-testid="category-bytes"]')).toBeNull();
  });

  it('opens the videos page from the large videos card, with the same words as the others', () => {
    const el = mountUi(CleanupCategory, {
      category: wire({ kind: 'large_videos', filter: null }),
      onfiles: vi.fn(),
      onmerge: vi.fn(),
    });
    const link = el.querySelector('a[data-testid="category-open"]')!;
    expect(link.getAttribute('href')).toBe('/p/holiday/library/videos');
    expect(link.textContent!.trim()).toBe('Show these videos');
  });

  it('reads a capped count as 10,000+', () => {
    const el = mountUi(CleanupCategory, {
      category: wire({ bytes_moved: 0, count: 10_000, count_capped: true }),
      onfiles: vi.fn(),
      onmerge: vi.fn(),
    });
    expect(el.querySelector('[data-testid="category-count"]')!.textContent).toBe(
      '10,000+',
    );
  });

  it('reads a count that did not finish as many, never zero', () => {
    const el = mountUi(CleanupCategory, {
      category: wire({ count: 0, count_unknown: true }),
      onfiles: vi.fn(),
      onmerge: vi.fn(),
    });
    expect(el.querySelector('[data-testid="category-count"]')!.textContent).toBe('many');
  });

  it('offers the files list for repeated files and Keep the best for near copies only', () => {
    const onfiles = vi.fn();
    const onmerge = vi.fn();
    const files = mountUi(CleanupCategory, {
      category: wire({ kind: 'duplicate_files', filter: null }),
      onfiles,
      onmerge,
    });
    (files.querySelector('[data-testid="category-files"]') as HTMLButtonElement).click();
    expect(onfiles).toHaveBeenCalledOnce();
    expect(files.querySelector('[data-testid="category-merge"]')).toBeNull();

    const near = mountUi(CleanupCategory, {
      category: wire({ kind: 'near_copies' }),
      onfiles,
      onmerge,
    });
    (near.querySelector('[data-testid="category-merge"]') as HTMLButtonElement).click();
    expect(onmerge).toHaveBeenCalledOnce();
    expect(near.querySelector('[data-testid="category-files"]')).toBeNull();
  });

  it('offers Keep the best only when there are near copies to merge', () => {
    const none = mountUi(CleanupCategory, {
      category: wire({ kind: 'near_copies', count: 0 }),
      onfiles: vi.fn(),
      onmerge: vi.fn(),
    });
    expect(none.querySelector('[data-testid="category-merge"]')).toBeNull();
    const capped = mountUi(CleanupCategory, {
      category: wire({ kind: 'near_copies', count: 10_000, count_capped: true }),
      onfiles: vi.fn(),
      onmerge: vi.fn(),
    });
    expect(capped.querySelector('[data-testid="category-merge"]')).not.toBeNull();
  });
});
