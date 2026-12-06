/** Which search a reading allows: a failed question runs none; an unread sentence runs as typed. */
import { describe, expect, it } from 'vitest';
import type { LibraryFilter, Understood } from '$contracts/ts/libraryWire';
import { effectiveSearch, type Reading } from '$lib/library/searchReading';

const filter = { person: ['a'] } as unknown as LibraryFilter;
const search = { q: 'what did we eat', filter };
const reading = (over: Partial<Reading>): Reading => ({
  key: 'k',
  understood: null,
  note: null,
  modelLabel: null,
  ...over,
});

const understood = (over: Partial<Understood>): Understood => ({
  sentence: 'cats on the beach in Italy',
  chips: [],
  words: 'beach',
  query: 'cats on the beach',
  filter: { place: ['country:IT'] } as unknown as LibraryFilter,
  unsure: false,
  note: null,
  language: 'en',
  ...over,
});

describe('effectiveSearch', () => {
  it('searches the served query with the served filter added, not the leftover words', () => {
    const got = effectiveSearch(search, reading({ understood: understood({}) }));
    expect(got?.q).toBe('cats on the beach');
    expect(got?.filter.place).toEqual(['country:IT']);
    expect(got?.filter.person).toEqual(['a']);
  });
  it('carries the language the sentence was read in to the search of its words', () => {
    const got = effectiveSearch(
      search,
      reading({ understood: understood({ query: 'playa', language: 'es' }) }),
    );
    expect(got).toMatchObject({ q: 'playa', language: 'es' });
  });
  it('searches no words when nothing is left of the sentence', () => {
    const got = effectiveSearch(
      search,
      reading({ understood: understood({ query: null }) }),
    );
    expect(got?.q).toBe('');
  });
  it('searches nothing for a question that failed', () => {
    expect(
      effectiveSearch(search, reading({ failure: 'The model is busy.' })),
    ).toBeNull();
  });
  it('waits while the sentence is being read', () => {
    expect(effectiveSearch(search, null)).toBeNull();
  });
  it('searches the words as typed when the sentence could not be understood', () => {
    expect(effectiveSearch(search, reading({ note: 'Not sure.' }))).toEqual(search);
  });
  it('searches the filter alone when there are no words', () => {
    expect(effectiveSearch({ q: '', filter }, null)).toEqual({ q: '', filter });
  });
});
