import { beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { getSearch } from '$lib/api_libraryPlaces';
import { getColourPhotos } from '$lib/api_libraryBrowse';
import { mountUi } from '$lib/test/mountUi';
import { visit } from '$lib/test/pageState.svelte';
import Page from './+page.svelte';

vi.mock('$app/state', async () => await import('$lib/test/pageState.svelte'));
vi.mock('$app/navigation', () => ({
  goto: vi.fn(),
  afterNavigate: vi.fn(),
  beforeNavigate: vi.fn(),
  invalidateAll: vi.fn(),
}));
vi.mock('$app/paths', () => ({ resolve: (p: string) => p }));
vi.mock('$lib/api_libraryBrowse', () => ({
  getColours: vi.fn(() =>
    Promise.resolve({
      colours: [{ name: 'red', label: 'Red', swatch: '#d32f2f' }],
      without_colours: 0,
      without_colours_capped: false,
      sentence: 'Every photo has its colors.',
    }),
  ),
  getColourPhotos: vi.fn(),
  saveSearch: vi.fn(),
}));
vi.mock('$lib/api_processing', () => ({
  getProcessing: vi.fn(() =>
    Promise.resolve({
      effects: [
        {
          feature: 'text_search',
          label: 'Text in photos',
          available: false,
          sentence: 'Text in new photos is not read, so it cannot be searched.',
          needs: ['ocr'],
        },
      ],
    }),
  ),
}));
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

  it('titles the column of filters beside it, so the invitation to pick a filter has a place', async () => {
    const el = mountUi(Page);
    await new Promise((r) => setTimeout(r, 0));
    flushSync();
    const aside = el.querySelector('aside')!;
    const title = el.querySelector(`#${aside.getAttribute('aria-labelledby')}`)!;
    expect(title.textContent!.trim()).toBe('Filters');
  });

  it('shows the served sentence when the Processing choice turned text reading off', async () => {
    const el = mountUi(Page);
    await vi.waitFor(() => {
      flushSync();
      expect(el.querySelector('[data-testid=stage-off-banner]')).not.toBeNull();
    });
    expect(el.querySelector('[data-testid=stage-off-banner]')!.textContent).toContain(
      'Text in new photos is not read, so it cannot be searched.',
    );
  });

  it('says in the box help that a note is searched too', () => {
    const el = mountUi(Page);
    expect(el.querySelector('#search-help')!.textContent!.trim()).toBe(
      'Words, a place, a keyword, a camera, a note or text read in photos.',
    );
  });
});

const tile = {
  image_id: 'img-1',
  aspect: 1.5,
  thumbhash: null,
  thumbnail_url: '/t/img-1',
  taken_local: null,
  favourite: false,
  pick: 'none',
  badges: [],
  alt: 'a red door',
  stack_size: null,
  motion_url: null,
  panorama: null,
  media_kind: 'photo',
  analysis_words: null,
  duration_s: null,
  duration_words: null,
  preview_url: null,
  redact: [],
  redact_pending: false,
};

async function settle(): Promise<void> {
  for (let i = 0; i < 5; i += 1) {
    await new Promise((r) => setTimeout(r, 0));
    flushSync();
  }
}

describe('the search page with one color picked', () => {
  beforeEach(() => {
    vi.stubGlobal(
      'ResizeObserver',
      class {
        observe() {}
        unobserve() {}
        disconnect() {}
      },
    );
    vi.mocked(getColourPhotos).mockReset();
    vi.mocked(getSearch).mockClear();
    vi.mocked(getColourPhotos).mockResolvedValue({
      colour: 'red',
      photos: [tile],
      next_cursor: null,
      total: 1,
      total_capped: false,
      total_unknown: false,
    });
  });

  it("shows the color's list, strongest first, from its own route", async () => {
    visit('/p/demo/library/search?colour=red');
    const el = mountUi(Page);
    await settle();
    expect(getColourPhotos).toHaveBeenCalledOnce();
    expect(vi.mocked(getColourPhotos).mock.calls[0][0]).toBe('red');
    expect(getSearch).not.toHaveBeenCalled();
    expect(el.querySelector('[data-testid="colour-ranked"]')!.textContent!.trim()).toBe(
      'Strongest Red first',
    );
    expect(el.querySelector('[data-testid="search-echo"]')).toBeNull();
  });

  it('reads the search, not the color list, once words are typed', async () => {
    vi.mocked(getSearch).mockResolvedValue({
      photos: [],
      next_cursor: null,
      total: 0,
      total_capped: false,
      total_unknown: false,
      query_echo: 'beach',
      collections: [],
    } as never);
    visit('/p/demo/library/search?colour=red&q=beach');
    mountUi(Page);
    await settle();
    expect(getColourPhotos).not.toHaveBeenCalled();
  });
});

describe('the words of the results name what was found', () => {
  const found = (media_kind: string) => ({
    photos: [
      { ...tile, media_kind },
      { ...tile, image_id: 'p2', media_kind },
    ],
    next_cursor: null,
    total: 2,
    total_capped: false,
    total_unknown: false,
    query_echo: 'beach',
    collections: [],
  });

  beforeEach(() => {
    vi.stubGlobal(
      'ResizeObserver',
      class {
        observe() {}
        unobserve() {}
        disconnect() {}
      },
    );
  });

  it('says videos for a search that found only videos', async () => {
    vi.mocked(getSearch).mockResolvedValue(found('video') as never);
    visit('/p/demo/library/search?q=beach');
    const el = mountUi(Page);
    await settle();
    expect(el.querySelector('[data-testid="search-echo"]')!.textContent!.trim()).toBe(
      'Showing videos for beach',
    );
    expect(el.textContent).toContain('2 videos');
    expect(el.textContent).not.toContain('2 photos');
  });

  it('says photos for photos and photos and videos for a mix', async () => {
    vi.mocked(getSearch).mockResolvedValue(found('photo') as never);
    visit('/p/demo/library/search?q=beach');
    let el = mountUi(Page);
    await settle();
    expect(el.querySelector('[data-testid="search-echo"]')!.textContent!.trim()).toBe(
      'Showing photos for beach',
    );
    const mixed = found('photo');
    mixed.photos[1] = { ...mixed.photos[1], media_kind: 'video' };
    vi.mocked(getSearch).mockResolvedValue(mixed as never);
    visit('/p/demo/library/search?q=beach&x=1');
    el = mountUi(Page);
    await settle();
    expect(el.querySelector('[data-testid="search-echo"]')!.textContent!.trim()).toBe(
      'Showing photos and videos for beach',
    );
    expect(el.textContent).toContain('2 items');
  });
});
