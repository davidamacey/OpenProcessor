import { describe, expect, it } from 'vitest';
import { NO_FILTER } from '$lib/library/timelineStore.svelte';
import {
  contextOf,
  neighboursQuery,
  openAt,
  tileHref,
  photoHref,
  viewerBackWords,
} from '$lib/library/viewerContext';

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
      collapse_stacks: false,
      quality: 'low',
      eyes: 'open',
      smiling: true,
      event: ['ev1'],
      trip: ['tr1'],
      folder: null,
      rule: null,
      size_min_bytes: null,
      size_max_bytes: null,
      colour: null,
      media_kind: 'video',
      plate_text: null,
      plate_text_match: null,
      plate_text_to_check: true,
    },
  };

  it('keeps every term, so the viewer walks the photos the grid showed', () => {
    const href = photoHref('p1', FULL, 'holiday');
    expect(contextOf(new URL(`http://x${href}`))).toEqual(FULL);
  });

  it('carries the second of a search hit so the player opens there, and never carries it onward', () => {
    const ctx = { context: 'search', filter: NO_FILTER, q: 'beach' };
    const at = new URL(`http://x${photoHref('v1', ctx, 'holiday', 41.5)}`);
    expect(at.searchParams.get('t')).toBe('41.5');
    expect(openAt(at)).toBe(41.5);
    expect(contextOf(at)).toEqual(ctx);
    const plain = new URL(`http://x${photoHref('v1', ctx, 'holiday')}`);
    expect(plain.searchParams.has('t')).toBe(false);
    expect(openAt(plain)).toBeNull();
    for (const bad of ['-1', 'abc', '', 'Infinity']) {
      expect(openAt(new URL(`http://x/p?t=${bad}`))).toBeNull();
    }
  });

  it('opens a tile at its moment: a video found by a class, a person or a highlight seeks, a photo does not', () => {
    const ctx = { context: 'timeline', filter: { ...NO_FILTER, person: ['p1'] } };
    const video = { image_id: 'v1', moment: { t_s: 31 } };
    const seeks = new URL(`http://x${tileHref(video, ctx, 'holiday')}`);
    expect(openAt(seeks)).toBe(31);
    expect(contextOf(seeks)).toEqual(ctx);
    for (const none of [{ image_id: 'v2', moment: null }, { image_id: 'p3' }]) {
      expect(openAt(new URL(`http://x${tileHref(none, ctx, 'holiday')}`))).toBeNull();
    }
  });

  it('carries a favorites list, a keyword list and a hidden list into the viewer', () => {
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

describe('the order and the words of a list ride in the address', () => {
  it('keeps Recently added in its own order, and leaves the default order out', () => {
    const added = { context: 'timeline', filter: NO_FILTER, order: 'added' as const };
    const href = photoHref('p1', added, 'holiday');
    expect(href).toBe('/p/holiday/library/photo/p1?order=added');
    expect(contextOf(new URL(`http://x${href}`))).toEqual(added);
    expect(
      photoHref(
        'p1',
        { context: 'timeline', filter: NO_FILTER, order: 'taken' },
        'holiday',
      ),
    ).not.toContain('order');
  });

  it('keeps the words of a search beside its filter, so the viewer walks the ranked results', () => {
    const search = {
      context: 'search',
      q: 'red umbrella',
      filter: { ...NO_FILTER, place: ['country:PT'] },
    };
    const href = photoHref('p1', search, 'holiday');
    expect(href).toContain('context=search');
    expect(contextOf(new URL(`http://x${href}`))).toEqual(search);
  });

  it('keeps the language of the sentence beside the words, and asks the neighbors in it', () => {
    const search = {
      context: 'search',
      q: 'playa',
      language: 'es',
      filter: NO_FILTER,
    };
    const href = photoHref('p1', search, 'holiday');
    expect(new URL(`http://x${href}`).searchParams.get('language')).toBe('es');
    expect(contextOf(new URL(`http://x${href}`))).toEqual(search);
    expect(neighboursQuery(search, 5)).toMatchObject({ q: 'playa', language: 'es' });
    expect(
      neighboursQuery({ context: 'search', filter: NO_FILTER }, 5).language,
    ).toBeNull();
  });

  it('keeps a track as the context', () => {
    const track = { context: 'track:t1', filter: NO_FILTER };
    expect(contextOf(new URL(`http://x${photoHref('p1', track, 'holiday')}`))).toEqual(
      track,
    );
  });
});

describe('neighboursQuery', () => {
  it('is the filter with the context, as the route reads it', () => {
    expect(neighboursQuery({ context: 'timeline', filter: NO_FILTER }, 3)).toEqual({
      ...NO_FILTER,
      context: 'timeline',
      order: 'taken',
      q: null,
      language: null,
      example_image_id: null,
      reach: 3,
    });
  });

  it('asks for the order and the words of the list', () => {
    expect(
      neighboursQuery(
        { context: 'search', filter: NO_FILTER, order: 'added', q: 'dog' },
        1,
      ),
    ).toMatchObject({ context: 'search', order: 'added', q: 'dog' });
  });
});

describe('viewerBackWords', () => {
  const words = (search: string) => viewerBackWords(contextOf(url(search)));

  it('names the list the photo was opened from', () => {
    expect(words('')).toBe('Photos');
    expect(words('?context=search&q=beach')).toBe('Search results');
    expect(words('?context=track%3At1')).toBe('Track');
    expect(words('?context=smart_album%3As1')).toBe('Smart album');
    expect(words('?album=a1')).toBe('Album');
    expect(words('?person=p1')).toBe('Person');
    expect(words('?keyword=sea')).toBe('Keyword');
    expect(words('?place=Lisbon')).toBe('Place');
    expect(words('?event=e1')).toBe('Event');
    expect(words('?media_kind=video')).toBe('Videos');
  });

  it('keeps a search first: videos found by words are search results', () => {
    expect(words('?context=search&q=beach&media_kind=video')).toBe('Search results');
  });
});
