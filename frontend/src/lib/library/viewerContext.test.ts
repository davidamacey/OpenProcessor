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
