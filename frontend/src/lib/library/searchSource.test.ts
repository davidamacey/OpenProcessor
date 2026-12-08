/** Which route the Search screen reads: one colour alone is the colour's ranked list, anything else the search. */
import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { LibraryFilter } from '$contracts/ts/libraryWire';
import { NO_FILTER } from '$lib/library/timelineStore.svelte';

const getSearch = vi.fn();
const getColourPhotos = vi.fn();
vi.mock('$lib/api_libraryPlaces', () => ({
  getSearch: (...a: unknown[]) => getSearch(...a),
}));
vi.mock('$lib/api_libraryBrowse', () => ({
  getColourPhotos: (...a: unknown[]) => getColourPhotos(...a),
}));

const { fetchSearchPage, rankedColour, viewerContextFor } =
  await import('$lib/library/searchSource');

const only = (
  colour: string[] | null,
  over: Partial<LibraryFilter> = {},
): LibraryFilter => ({
  ...NO_FILTER,
  colour,
  ...over,
});

const tile = { image_id: 'a' };
const total = { total: 1, total_capped: false, total_unknown: false, next_cursor: null };

beforeEach(() => {
  getSearch.mockReset();
  getColourPhotos.mockReset();
});

describe('rankedColour', () => {
  it('is the color when it is the only term and no words are typed', () => {
    expect(rankedColour({ q: '', filter: only(['red']) })).toBe('red');
  });
  it('is none for two colors, no color, words, or any other term', () => {
    expect(rankedColour({ q: '', filter: only(['red', 'blue']) })).toBeNull();
    expect(rankedColour({ q: '', filter: only(null) })).toBeNull();
    expect(rankedColour({ q: 'beach', filter: only(['red']) })).toBeNull();
    expect(
      rankedColour({ q: '', filter: only(['red'], { place: ['country:PT'] }) }),
    ).toBeNull();
    expect(
      rankedColour({ q: '', filter: only(['red'], { favourite: true }) }),
    ).toBeNull();
    expect(
      rankedColour({ q: '', filter: only(['red'], { visibility: 'trash' }) }),
    ).toBeNull();
  });
  it('ignores terms that are set but empty', () => {
    expect(
      rankedColour({ q: '', filter: only(['red'], { place: [], keyword: null }) }),
    ).toBe('red');
  });
});

describe('fetchSearchPage', () => {
  it("reads the color's ranked list, without the color term, when one color is the only filter", async () => {
    getColourPhotos.mockResolvedValue({ colour: 'red', photos: [tile], ...total });
    const page = await fetchSearchPage({ q: '', filter: only(['red']) }, 'c1', 100);
    expect(getSearch).not.toHaveBeenCalled();
    expect(getColourPhotos).toHaveBeenCalledOnce();
    const [colour, query] = getColourPhotos.mock.calls[0];
    expect(colour).toBe('red');
    expect(query).toMatchObject({ cursor: 'c1', limit: 100, colour: null });
    expect(page).toEqual({
      photos: [tile],
      ...total,
      echo: null,
      collections: [],
      ranked: 'red',
    });
  });

  it('reads the search for words, other terms or several colors', async () => {
    getSearch.mockResolvedValue({
      photos: [tile],
      ...total,
      query_echo: 'beach',
      collections: [{ id: 'x' }],
    });
    for (const state of [
      { q: 'beach', filter: only(['red']) },
      { q: '', filter: only(['red'], { place: ['country:PT'] }) },
      { q: '', filter: only(['red', 'blue']) },
    ]) {
      const page = await fetchSearchPage(state, null, 50);
      expect(page.ranked).toBeNull();
      expect(page.echo).toBe('beach');
      expect(page.collections).toEqual([{ id: 'x' }]);
    }
    expect(getColourPhotos).not.toHaveBeenCalled();
    expect(getSearch).toHaveBeenCalledTimes(3);
    expect(getSearch.mock.calls[0][0]).toMatchObject({
      q: 'beach',
      cursor: null,
      limit: 50,
    });
  });

  it('passes the abort signal on', async () => {
    getColourPhotos.mockResolvedValue({ colour: 'red', photos: [], ...total });
    const ctrl = new AbortController();
    await fetchSearchPage({ q: '', filter: only(['red']) }, null, 10, ctrl.signal);
    expect(getColourPhotos.mock.calls[0][2]).toBe(ctrl.signal);
  });
});

describe('the language of the sentence', () => {
  it('is sent with the words of a search, and not without words', async () => {
    getSearch.mockResolvedValue({
      photos: [],
      ...total,
      query_echo: '',
      collections: [],
    });
    await fetchSearchPage({ q: 'playa', filter: only(null), language: 'es' }, null, 10);
    expect(getSearch.mock.calls[0][0]).toMatchObject({ q: 'playa', language: 'es' });
    getSearch.mockClear();
    await fetchSearchPage({ q: '', filter: only(null), language: 'es' }, null, 10);
    expect(getSearch.mock.calls[0][0]).toMatchObject({ q: null, language: null });
  });
  it('rides in the viewer context of the search with its words', () => {
    expect(viewerContextFor({ q: 'playa', filter: only(null), language: 'es' })).toEqual({
      context: 'search',
      filter: only(null),
      q: 'playa',
      language: 'es',
    });
    expect(viewerContextFor({ q: '', filter: only(null), language: 'es' })).toEqual({
      context: 'search',
      filter: only(null),
    });
  });
});

describe('viewerContextFor', () => {
  it("walks the color's list by strength, without the color term, for one color alone", () => {
    expect(viewerContextFor({ q: '', filter: only(['red']) })).toEqual({
      context: 'colour:red',
      filter: only(null),
    });
  });
  it('walks the search, with its words, for anything else', () => {
    const filter = only(['red'], { place: ['country:PT'] });
    expect(viewerContextFor({ q: 'beach', filter })).toEqual({
      context: 'search',
      filter,
      q: 'beach',
    });
    expect(viewerContextFor({ q: '', filter })).toEqual({ context: 'search', filter });
  });
});
