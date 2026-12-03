import { describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountUi } from '$lib/test/mountUi';
import Page from './+page.svelte';

vi.mock('$app/state', async () => await import('$lib/test/pageState.svelte'));
vi.mock('$app/navigation', () => ({
  goto: vi.fn(),
  afterNavigate: vi.fn(),
  beforeNavigate: vi.fn(),
  invalidateAll: vi.fn(),
}));
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));
vi.mock('$lib/api_libraryPlaces', () => ({
  getSearch: vi.fn(() => new Promise(() => {})),
  getFacets: vi.fn(() => new Promise(() => {})),
  getSearchSuggest: vi.fn(),
}));

describe('the search page, before a search', () => {
  it('invites a search without saying where the filters are', async () => {
    const el = mountUi(Page);
    await new Promise((r) => setTimeout(r, 0));
    flushSync();
    expect(el.textContent).toContain('Search your photos');
    expect(el.textContent).not.toContain('beside the box');
    expect(el.textContent).toContain('or pick a filter.');
  });

  it('says in the box help that a note is searched too', () => {
    const el = mountUi(Page);
    expect(el.querySelector('#search-help')!.textContent!.trim()).toBe(
      'Words, a place, a keyword, a camera, a note or text read in photos.',
    );
  });
});
