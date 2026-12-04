import { describe, expect, it } from 'vitest';
import { positionOf, withPosition } from '$lib/map/viewUrl';

describe('positionOf', () => {
  it('reads the centre and zoom the address carries', () => {
    const p = new URLSearchParams('view=map&center=-122.4194,37.7749&zoom=11.25');
    expect(positionOf(p)).toEqual({ center: [-122.4194, 37.7749], zoom: 11.25 });
  });

  it('no position without both, or with anything that is not a place on Earth', () => {
    expect(positionOf(new URLSearchParams('view=map'))).toBeNull();
    expect(positionOf(new URLSearchParams('center=1,2'))).toBeNull();
    expect(positionOf(new URLSearchParams('center=a,b&zoom=3'))).toBeNull();
    expect(positionOf(new URLSearchParams('center=1,95&zoom=3'))).toBeNull();
    expect(positionOf(new URLSearchParams('center=181,2&zoom=3'))).toBeNull();
    expect(positionOf(new URLSearchParams('center=1,2&zoom=-1'))).toBeNull();
    expect(positionOf(new URLSearchParams('center=1,2,3&zoom=3'))).toBeNull();
  });
});

describe('withPosition', () => {
  it('writes the position into the address and keeps every other term', () => {
    const url = new URL('http://x/p/a/library/places?view=map&from=2020-01-01');
    const next = withPosition(url, { center: [-122.419416, 37.774929], zoom: 11.2567 });
    expect(next.searchParams.get('view')).toBe('map');
    expect(next.searchParams.get('from')).toBe('2020-01-01');
    expect(next.searchParams.get('center')).toBe('-122.4194,37.7749');
    expect(next.searchParams.get('zoom')).toBe('11.26');
    expect(positionOf(next.searchParams)).toEqual({
      center: [-122.4194, 37.7749],
      zoom: 11.26,
    });
  });

  it('does not change the url it is given', () => {
    const url = new URL('http://x/p/a/library/places?view=map');
    withPosition(url, { center: [1, 2], zoom: 3 });
    expect(url.search).toBe('?view=map');
  });
});
