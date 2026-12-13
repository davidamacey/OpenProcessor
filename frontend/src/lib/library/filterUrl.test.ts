import { describe, expect, it } from 'vitest';
import { filterOf, filterQuery, withFilter } from '$lib/library/libraryUrl';
import { searchQueryOf, searchStateOf } from '$lib/library/searchUrl';
import { NO_FILTER } from '$lib/library/timelineStore.svelte';

const url = (search: string, path = 'library') =>
  new URL(`http://x/p/holiday/${path}${search}`);
const RULE = { match: 'all', rules: [{ field: 'favourite', op: 'is', value: true }] };

describe('the browse terms of an address', () => {
  it('reads the folder, the colors, the file size, the dates and the map area', () => {
    const f = filterOf(
      url(
        '?folder=source%2Fnas%2F2019&colour=red&colour=blue&size_min=1048576&size_max=5242880&from=2019-06-01&to=2019-06-30&bbox=-9.5,38.6,-9,38.9',
      ),
    );
    expect(f.folder).toBe('source/nas/2019');
    expect(f.colour).toEqual(['red', 'blue']);
    expect(f.size_min_bytes).toBe(1048576);
    expect(f.size_max_bytes).toBe(5242880);
    expect(f.taken_from).toBe('2019-06-01');
    expect(f.taken_to).toBe('2019-06-30');
    expect(f.geo_bbox).toEqual([-9.5, 38.6, -9, 38.9]);
  });

  it('does not map an eyes key: it is neither read nor kept in the filter', () => {
    const f = filterOf(url('?eyes=closed&smiling=true'));
    expect(f).toEqual({ ...NO_FILTER, smiling: true });
    expect(filterQuery(f)).toBe('smiling=true');
    expect(Object.keys(f)).not.toContain('eyes');
  });

  it('reads a grouped filter as the JSON the wire takes, and ignores one that is not JSON', () => {
    const f = filterOf(url(`?rule=${encodeURIComponent(JSON.stringify(RULE))}`));
    expect(JSON.parse(f.rule!)).toEqual(RULE);
    expect(filterOf(url('?rule=%7Bnot')).rule).toBeNull();
  });

  it('leaves every term out when the address has none', () => {
    expect(filterOf(url(''))).toEqual(NO_FILTER);
  });

  it('ignores a size that is not a whole number of bytes, and a box that is not four numbers', () => {
    const f = filterOf(url('?size_min=abc&size_max=-4&bbox=1,2,3'));
    expect(f.size_min_bytes).toBeNull();
    expect(f.size_max_bytes).toBeNull();
    expect(f.geo_bbox).toBeNull();
  });
});

describe('a plate text in an address', () => {
  it('reads the plate and how it matches, and writes them back', () => {
    const f = filterOf(url('?plate_text=ABC-123&plate_text_match=fuzzy'));
    expect(f.plate_text).toBe('ABC-123');
    expect(f.plate_text_match).toBe('fuzzy');
    expect(filterQuery(f)).toBe('plate_text=ABC-123&plate_text_match=fuzzy');
  });

  it('leaves the match out when it is not set, and drops one the wire does not have', () => {
    expect(filterOf(url('?plate_text=AB1')).plate_text_match).toBeNull();
    expect(filterQuery(filterOf(url('?plate_text=AB1')))).toBe('plate_text=AB1');
    expect(
      filterOf(url('?plate_text=AB1&plate_text_match=soundex')).plate_text_match,
    ).toBeNull();
  });

  it('reads the plates to check and writes them back, and leaves them out when false', () => {
    const f = filterOf(url('?plate_text_to_check=true'));
    expect(f.plate_text_to_check).toBe(true);
    expect(filterQuery(f)).toBe('plate_text_to_check=true');
    expect(filterOf(url('?plate_text_to_check=false')).plate_text_to_check).toBeNull();
    expect(filterQuery({ ...NO_FILTER, plate_text_to_check: false })).toBe('');
  });

  it('has no match without a plate', () => {
    expect(filterOf(url('?plate_text_match=exact'))).toEqual(NO_FILTER);
    expect(filterQuery({ ...NO_FILTER, plate_text_match: 'exact' })).toBe('');
  });

  it('is read by the search address too, and replaced with the filter of an address', () => {
    const filter = {
      ...NO_FILTER,
      plate_text: 'ABC123',
      plate_text_match: 'fragment',
    };
    expect(
      searchStateOf(url(`?${searchQueryOf({ q: '', filter })}`, 'library/search')).filter,
    ).toEqual(filter);
    const at = {
      pathname: '/p/h/library',
      search: '?plate_text=OLD&plate_text_match=exact&zoom=day',
    };
    expect(withFilter(at, { ...NO_FILTER, plate_text: 'NEW' })).toBe(
      '/p/h/library?zoom=day&plate_text=NEW',
    );
  });
});

describe('writing a filter back into an address', () => {
  it('writes only the terms that are set, and reads back what it wrote', () => {
    const filter = {
      ...NO_FILTER,
      class_name: ['dog'],
      quality: 'low',
      smiling: false,
      folder: 'source/nas/2019',
      colour: ['red'],
      size_min_bytes: 1048576,
      taken_from: '2019-06-01',
      taken_to: '2019-06-30',
      geo_bbox: [-9.5, 38.6, -9, 38.9],
      rule: JSON.stringify(RULE),
    };
    const query = filterQuery(filter);
    expect(filterOf(url(query ? `?${query}` : ''))).toEqual(filter);
    expect(filterQuery(NO_FILTER)).toBe('');
  });

  it('is the same grammar the search address uses', () => {
    const filter = { ...NO_FILTER, folder: 'a/b', colour: ['green'], size_max_bytes: 9 };
    const search = searchStateOf(
      url(`?${searchQueryOf({ q: 'dog', filter })}`, 'library/search'),
    );
    expect(search.q).toBe('dog');
    expect(search.filter).toEqual(filter);
  });
});

describe('replacing the filter of an address', () => {
  it('swaps the filter terms and keeps every other key', () => {
    const at = { pathname: '/p/holiday/library', search: '?class=dog&zoom=day&folder=a' };
    expect(withFilter(at, { ...NO_FILTER, colour: ['red'] })).toBe(
      '/p/holiday/library?zoom=day&colour=red',
    );
    expect(withFilter(at, NO_FILTER)).toBe('/p/holiday/library?zoom=day');
  });
});
