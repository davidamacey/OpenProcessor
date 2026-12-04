import { describe, expect, it } from 'vitest';
import { filterTerms } from '$lib/library/facets';
import { mergeUnderstood, searchStateOf, searchQueryOf } from '$lib/library/searchUrl';
import { NO_FILTER } from '$lib/library/timelineStore.svelte';

const url = (search: string) => new URL(`http://x/p/holiday/library/search${search}`);

describe('a filter-only search address (a Places card or a map cell)', () => {
  it.each(['?place=locality%3A2267094', '?bbox=-9.2,38.6,-9,38.8'])(
    '%s has no words and one filter term, so the screen runs the search',
    (search) => {
      const state = searchStateOf(url(search));
      expect(state.q).toBe('');
      expect(filterTerms(state.filter, () => undefined)).toHaveLength(1);
    },
  );
});

describe('the search address', () => {
  it('reads nothing as an empty search', () => {
    expect(searchStateOf(url(''))).toEqual({
      q: '',
      filter: NO_FILTER,
      drop: [],
      pick: [],
      apply: [],
      ask: false,
    });
  });

  it('reads and writes the offered chips the person turned into filters', () => {
    const state = searchStateOf(url('?q=cats+on+the+beach&apply=class%3Acat'));
    expect(state.apply).toEqual(['class:cat']);
    expect(searchQueryOf(state)).toContain('apply=class%3Acat');
  });

  it('reads the words and every filter term', () => {
    const state = searchStateOf(
      url(
        '?q=beach+sunset&class=tree&class=dog&place=country%3APT&camera=Canon&lens=RF&keyword=trip&person=anna&text=exit+sign&album=alb-1&from=2019-01-01&to=2019-12-31&bbox=-9.5,38.6,-9,38.9',
      ),
    );
    expect(state.q).toBe('beach sunset');
    expect(state.filter).toEqual({
      ...NO_FILTER,
      class_name: ['tree', 'dog'],
      place: ['country:PT'],
      camera_model: ['Canon'],
      lens_model: ['RF'],
      keyword: ['trip'],
      person: ['anna'],
      text: 'exit sign',
      album: 'alb-1',
      taken_from: '2019-01-01',
      taken_to: '2019-12-31',
      geo_bbox: [-9.5, 38.6, -9, 38.9],
    });
  });

  it('ignores a box that is not four numbers', () => {
    expect(searchStateOf(url('?bbox=1,2,x,4')).filter.geo_bbox).toBeNull();
    expect(searchStateOf(url('?bbox=1,2,3')).filter.geo_bbox).toBeNull();
  });

  it('writes a state back so that reading it again gives the same state', () => {
    const state = {
      q: 'beach',
      drop: [],
      pick: [],
      apply: [],
      ask: false,
      filter: {
        ...NO_FILTER,
        class_name: ['tree'],
        place: ['country:PT'],
        text: 'exit sign',
        album: 'alb-1',
        geo_bbox: [-9.5, 38.6, -9, 38.9],
        taken_from: '2019-01-01',
        taken_to: '2019-12-31',
      },
    };
    const query = searchQueryOf(state);
    expect(searchStateOf(url(`?${query}`))).toEqual(state);
    expect(searchQueryOf({ q: '', filter: NO_FILTER })).toBe('');
  });
});

describe('the sentence in the address', () => {
  it('reads the chips taken out, the readings chosen and the question flag', () => {
    const state = searchStateOf(
      url(
        '?q=paris+pizza&drop=date%3A2019&drop=place%3Acountry%3AIT&pick=person%3Aa1&ask=1',
      ),
    );
    expect(state.drop).toEqual(['date:2019', 'place:country:IT']);
    expect(state.pick).toEqual(['person:a1']);
    expect(state.ask).toBe(true);
  });

  it('writes them back so that reading again gives the same state', () => {
    const state = {
      q: 'paris pizza',
      filter: NO_FILTER,
      drop: ['date:2019', 'place:country:IT'],
      pick: ['person:a1'],
      apply: ['class:cat'],
      ask: true,
    };
    const query = searchQueryOf(state);
    expect(query).toContain('drop=date%3A2019&drop=place%3Acountry%3AIT');
    expect(searchStateOf(url(`?${query}`))).toEqual(state);
  });

  it('leaves out what is empty, so a plain search keeps its short address', () => {
    expect(
      searchQueryOf({
        q: 'beach',
        filter: NO_FILTER,
        drop: [],
        pick: [],
        apply: [],
        ask: false,
      }),
    ).toBe('q=beach');
  });
});

describe('mergeUnderstood', () => {
  const served = (over: Record<string, unknown>) => over as never;

  it('adds the served lists to the lists already chosen, no value twice', () => {
    const base = { ...NO_FILTER, place: ['country:PT'], keyword: ['trip'] };
    const out = mergeUnderstood(
      base,
      served({ place: ['country:PT', 'country:IT'], person: ['anna'] }),
    );
    expect(out.place).toEqual(['country:PT', 'country:IT']);
    expect(out.keyword).toEqual(['trip']);
    expect(out.person).toEqual(['anna']);
  });

  it('takes the served dates and the served any-of people, and reads a missing term as none', () => {
    const out = mergeUnderstood(
      NO_FILTER,
      served({
        taken_from: '2019-06-01',
        taken_to: '2019-08-31',
        person_any: ['a', 'b'],
      }),
    );
    expect(out.taken_from).toBe('2019-06-01');
    expect(out.taken_to).toBe('2019-08-31');
    expect(out.person_any).toEqual(['a', 'b']);
    expect(out.text).toBeNull();
    expect(out.album).toBeNull();
  });

  it('keeps the grouped filter the person built, and takes the served one only when there is none', () => {
    const own = '{"match":"all","rules":[]}';
    const chip = '{"match":"none","rules":[]}';
    expect(
      mergeUnderstood({ ...NO_FILTER, rule: own }, served({ rule: chip })).rule,
    ).toBe(own);
    expect(mergeUnderstood(NO_FILTER, served({ rule: chip })).rule).toBe(chip);
  });
});

describe('saved search address', () => {
  it('carries the opened saved search both ways', () => {
    const state = searchStateOf(new URL('http://x/?saved_search=ss1'));
    expect(state.filter.smart_album).toBe('ss1');
    expect(searchQueryOf(state)).toBe('saved_search=ss1');
  });
});
