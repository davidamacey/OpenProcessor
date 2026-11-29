/** Which search a reading allows: a failed question runs none; an unread sentence runs as typed. */
import { describe, expect, it } from 'vitest';
import type { LibraryFilter } from '$contracts/ts/libraryWire';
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

describe('effectiveSearch', () => {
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
