import { describe, expect, it } from 'vitest';
import { filterTerms } from '$lib/library/facets';
import { searchStateOf, searchQueryOf } from '$lib/library/searchUrl';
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
    expect(searchStateOf(url(''))).toEqual({ q: '', filter: NO_FILTER });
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
