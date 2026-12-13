import { beforeAll, describe, expect, it, vi } from 'vitest';
import { plateTextWords } from '$lib/plateText/wordsStore.svelte';
import { WORDS_FIXTURE } from '$lib/plateText/wordsFixture';
import { NO_FILTER } from '$lib/library/timelineStore.svelte';
import {
  type LabelOf,
  applySuggestion,
  filterTerms,
  isFacetOn,
  termText,
  toggleFacet,
} from '$lib/library/facets';

vi.mock('$lib/api_plateText', () => ({
  getPlateTextWords: () => Promise.resolve(WORDS_FIXTURE),
}));
beforeAll(() => plateTextWords.ensure());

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

describe('the chips of the browse terms', () => {
  const term = (filter: Partial<typeof NO_FILTER>, labelOf: LabelOf = () => undefined) =>
    filterTerms({ ...NO_FILTER, ...filter }, labelOf);

  it('names a folder by its path and takes it out again', () => {
    const [t] = term({ folder: 'source/nas/2019' });
    expect(termText(t!)).toBe('Folder: source/nas/2019');
    expect(t!.without.folder).toBeNull();
  });

  it('names a color by its served label, one chip per color', () => {
    const terms = term({ colour: ['red', 'blue'] }, (f, v) =>
      f === 'colour'
        ? ({ red: 'Red', blue: 'Blue' } as Record<string, string>)[v]
        : undefined,
    );
    expect(terms.map(termText)).toEqual(['Color: Red', 'Color: Blue']);
    expect(terms[0]!.without.colour).toEqual(['blue']);
    expect(terms[1]!.without.colour).toEqual(['red']);
  });

  it('says a file size as at least, at most or a range, in bytes units', () => {
    expect(termText(term({ size_min_bytes: 1_000_000 })[0]!)).toBe(
      'File size: at least 1.0 MB',
    );
    expect(termText(term({ size_max_bytes: 5_000_000 })[0]!)).toBe(
      'File size: at most 5.0 MB',
    );
    const both = term({ size_min_bytes: 1_000_000, size_max_bytes: 5_000_000 })[0]!;
    expect(termText(both)).toBe('File size: 1.0 MB to 5.0 MB');
    expect(both.without.size_min_bytes).toBeNull();
    expect(both.without.size_max_bytes).toBeNull();
  });

  it('names a plate search by its text, and a close or partial one by its served match word', () => {
    const exact = term({ plate_text: 'ABC123' })[0]!;
    expect(termText(exact)).toBe('Plate text: ABC123');
    const close = term({ plate_text: 'ABC123', plate_text_match: 'fuzzy' })[0]!;
    expect(termText(close)).toBe('Plate text: ABC123 (close)');
    expect(close.without.plate_text).toBeNull();
    expect(close.without.plate_text_match).toBeNull();
  });

  it('names the plates to check by the served word and takes the term out', () => {
    const [t] = term({ plate_text_to_check: true });
    expect(termText(t!)).toBe('Plate text: To check');
    expect(t!.without.plate_text_to_check).toBeNull();
  });

  it('names the eyes and smile terms and takes each out', () => {
    const eyes = term({ eyes: 'closed' })[0]!;
    expect(termText(eyes)).toBe('Eyes: Closed');
    expect(eyes.without.eyes).toBeNull();
    const smile = term({ smiling: false })[0]!;
    expect(termText(smile)).toBe('Smile: Not smiling');
    expect(smile.without.smiling).toBeNull();
  });

  it('shows a grouped filter as one chip that takes it out', () => {
    const [t] = term({ rule: '{"match":"all","rules":[]}' });
    expect(termText(t!)).toBe('Grouped filter');
    expect(t!.without.rule).toBeNull();
  });

  it('shows dates that are not a whole year as a range chip', () => {
    const [t] = term({ taken_from: '2019-06-01', taken_to: '2019-06-30' });
    // The browser's date format puts a thin space round the dash.
    expect(termText(t!).replace(/\s/g, ' ')).toBe('Dates: Jun 1 – 30, 2019');
    expect(t!.without.taken_from).toBeNull();
    expect(t!.without.taken_to).toBeNull();
    expect(
      term({ taken_from: '2019-01-01', taken_to: '2019-12-31' }).map(termText),
    ).toEqual(['Year: 2019']);
  });
});
