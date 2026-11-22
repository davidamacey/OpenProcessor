import { describe, expect, it } from 'vitest';
import { NO_FILTER } from '$lib/library/timelineStore.svelte';
import {
  applySuggestion,
  filterTerms,
  isFacetOn,
  termText,
  toggleFacet,
} from '$lib/library/facets';

describe('a facet value as a library filter term', () => {
  it('turns a class, a country, a camera, a lens and a keyword on and off', () => {
    for (const [field, value, key] of [
      ['class_name', 'tree', 'class_name'],
      ['place_country', 'country:PT', 'place'],
      ['camera_model', 'Canon EOS R5', 'camera_model'],
      ['lens_model', 'RF 24-70mm', 'lens_model'],
      ['keyword', 'holiday', 'keyword'],
    ] as const) {
      const on = toggleFacet(NO_FILTER, field, value);
      expect(on[key]).toEqual([value]);
      expect(isFacetOn(on, field, value)).toBe(true);
      const off = toggleFacet(on, field, value);
      expect(off[key]).toBeNull();
      expect(isFacetOn(off, field, value)).toBe(false);
    }
  });

  it('keeps the other values of a field when one is turned off', () => {
    const two = toggleFacet(
      toggleFacet(NO_FILTER, 'class_name', 'tree'),
      'class_name',
      'dog',
    );
    expect(two.class_name).toEqual(['tree', 'dog']);
    expect(toggleFacet(two, 'class_name', 'tree').class_name).toEqual(['dog']);
  });

  it('turns a year into the dates of that year, and one year replaces another', () => {
    const y2019 = toggleFacet(NO_FILTER, 'year', '2019');
    expect(y2019.taken_from).toBe('2019-01-01');
    expect(y2019.taken_to).toBe('2019-12-31');
    expect(isFacetOn(y2019, 'year', '2019')).toBe(true);
    const y2020 = toggleFacet(y2019, 'year', '2020');
    expect([y2020.taken_from, y2020.taken_to]).toEqual(['2020-01-01', '2020-12-31']);
    const none = toggleFacet(y2020, 'year', '2020');
    expect([none.taken_from, none.taken_to]).toEqual([null, null]);
  });

  it('lists one chip per applied term, with the filter that takes it out', () => {
    let filter = toggleFacet(NO_FILTER, 'year', '2019');
    filter = toggleFacet(filter, 'class_name', 'tree');
    filter = toggleFacet(filter, 'place_country', 'country:PT');
    filter = { ...filter, text: 'exit', geo_bbox: [1, 2, 3, 4] };
    const terms = filterTerms(filter, (f, v) =>
      f === 'place_country' && v === 'country:PT' ? 'Portugal' : undefined,
    );
    expect(terms.map((t) => [t.kind, termText(t)])).toEqual([
      ['other', 'Year: 2019'],
      ['class', 'Object: tree'],
      ['other', 'Place: Portugal'],
      ['other', 'Text: exit'],
      ['other', 'Map area'],
    ]);
    const tree = terms.find((t) => t.label === 'tree')!;
    expect(tree.without.class_name).toBeNull();
    expect(tree.without.place).toEqual(['country:PT']);
    expect(terms.find((t) => t.label === 'Map area')!.without.geo_bbox).toBeNull();
    expect(terms.find((t) => t.label === '2019')!.without.taken_from).toBeNull();
    expect(filterTerms(NO_FILTER, () => undefined)).toEqual([]);
  });

  it('does not show a place key when the server has not named the place yet', () => {
    const terms = filterTerms(
      toggleFacet(NO_FILTER, 'place_country', 'country:PT'),
      () => undefined,
    );
    expect(terms[0]!.label).toBe('Selected place');
  });

  it('adds a picked suggestion to the filter, keeping what is already there', () => {
    const base = toggleFacet(NO_FILTER, 'class_name', 'tree');
    const picked = applySuggestion(base, {
      ...NO_FILTER,
      class_name: ['dog'],
      place: ['country:PT'],
    });
    expect(picked.class_name).toEqual(['tree', 'dog']);
    expect(picked.place).toEqual(['country:PT']);
    expect(picked.visibility).toBe('default');
  });

  it('takes an album suggestion as the filter album, named by what the person picked', () => {
    const picked = applySuggestion(NO_FILTER, { ...NO_FILTER, album: 'alb-1' });
    expect(picked.album).toBe('alb-1');
    const [term] = filterTerms(picked, (f, v) =>
      f === 'album' && v === 'alb-1' ? 'Summer' : undefined,
    );
    expect([term!.kind, term!.label]).toEqual(['other', 'Summer']);
    expect(term!.without.album).toBeNull();
  });

  it('does not repeat a value the filter already has, and a text term replaces the old one', () => {
    const base = { ...toggleFacet(NO_FILTER, 'class_name', 'tree'), text: 'exit' };
    const picked = applySuggestion(base, {
      ...NO_FILTER,
      class_name: ['tree'],
      text: 'stop',
    });
    expect(picked.class_name).toEqual(['tree']);
    expect(picked.text).toBe('stop');
  });
});
