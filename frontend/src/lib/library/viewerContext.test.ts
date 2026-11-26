import { describe, expect, it } from 'vitest';
import { NO_FILTER } from '$lib/library/timelineStore.svelte';
import { contextOf, neighboursQuery, photoHref } from '$lib/library/viewerContext';

const url = (search: string) => new URL(`http://x/p/holiday/library/photo/p1${search}`);

describe('contextOf', () => {
  it('is the timeline with no filter when the address names nothing', () => {
    expect(contextOf(url(''))).toEqual({ context: 'timeline', filter: NO_FILTER });
  });

  it('reads the served context and the classes the list was narrowed to', () => {
    expect(contextOf(url('?context=album%3Aa1&class=widget&class=gadget'))).toEqual({
      context: 'album:a1',
      filter: { ...NO_FILTER, class_name: ['widget', 'gadget'] },
    });
  });
});

describe('the whole filter of a list rides in the address', () => {
  const FULL = {
    context: 'timeline',
    filter: {
      taken_from: '2020-01-01',
      taken_to: '2020-12-31',
      on_this_day: false,
      class_name: ['widget', 'gadget'],
      place: ['Lisbon'],
      geo_bbox: [-10, 38, -9, 39],
      camera_model: ['X-T3'],
      lens_model: ['XF35'],
      keyword: ['trip', 'family'],
      favourite: true,
      pick: 'pick',
      album: 'a1',
      not_in_album: true,
      has_location: true,
      text: 'beach',
      smart_album: 's1',
      person: ['pe1'],
      person_any: ['pe2', 'pe3'],
      visibility: 'archived',
    },
  };

  it('keeps every term, so the viewer walks the photos the grid showed', () => {
    const href = photoHref('p1', FULL, 'holiday');
    expect(contextOf(new URL(`http://x${href}`))).toEqual(FULL);
  });

  it('carries a favourites list, a keyword list and a hidden list into the viewer', () => {
    for (const filter of [
      { ...NO_FILTER, favourite: true },
      { ...NO_FILTER, keyword: ['trip'] },
      { ...NO_FILTER, visibility: 'hidden' },
    ]) {
      const ctx = { context: 'timeline', filter };
      expect(contextOf(new URL(`http://x${photoHref('p1', ctx, 'holiday')}`))).toEqual(
        ctx,
      );
    }
  });

  it('writes no term for what is not narrowed', () => {
    expect(
      photoHref('p1', { context: 'timeline', filter: NO_FILTER }, 'holiday'),
    ).not.toContain('?');
  });
});

describe('photoHref', () => {
  it('keeps the context and the classes in the address, so Back and a shared link keep them', () => {
    const ctx = { context: 'album:a1', filter: { ...NO_FILTER, class_name: ['widget'] } };
    const href = photoHref('p 2', ctx, 'holiday');
    expect(href).toBe('/p/holiday/library/photo/p%202?context=album%3Aa1&class=widget');
    expect(contextOf(new URL(`http://x${href}`))).toEqual(ctx);
  });

  it('leaves the timeline out of the address (it is the default)', () => {
    expect(photoHref('p1', { context: 'timeline', filter: NO_FILTER }, 'holiday')).toBe(
      '/p/holiday/library/photo/p1',
    );
  });
});

describe('neighboursQuery', () => {
  it('is the filter with the context, as the route reads it', () => {
    expect(neighboursQuery({ context: 'timeline', filter: NO_FILTER })).toEqual({
      ...NO_FILTER,
      context: 'timeline',
    });
  });
});
