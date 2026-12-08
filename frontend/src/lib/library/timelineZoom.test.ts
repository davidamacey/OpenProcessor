import { describe, expect, it } from 'vitest';
import { zoomIn, zoomOf, zoomOut, zoomQuery } from '$lib/library/timelineZoom';

describe('the timeline zoom', () => {
  it('reads year and day from the address and takes anything else as the month level', () => {
    expect(zoomOf(new URLSearchParams('zoom=year'))).toBe('year');
    expect(zoomOf(new URLSearchParams('zoom=day'))).toBe('day');
    expect(zoomOf(new URLSearchParams('zoom=month'))).toBe('month');
    expect(zoomOf(new URLSearchParams('zoom=decade'))).toBe('month');
    expect(zoomOf(new URLSearchParams(''))).toBe('month');
  });

  it('zooms in towards the day and out towards the year, and stops at the ends', () => {
    expect(zoomIn('year')).toBe('month');
    expect(zoomIn('month')).toBe('day');
    expect(zoomIn('day')).toBe('day');
    expect(zoomOut('day')).toBe('month');
    expect(zoomOut('month')).toBe('year');
    expect(zoomOut('year')).toBe('year');
  });

  it('keeps the month level out of the address and every other key in it', () => {
    const at = { pathname: '/p/h/library', search: '?class=dog' };
    expect(zoomQuery(at, 'day')).toBe('/p/h/library?class=dog&zoom=day');
    expect(zoomQuery({ ...at, search: '?class=dog&zoom=day' }, 'month')).toBe(
      '/p/h/library?class=dog',
    );
    expect(zoomQuery({ pathname: '/p/h/library', search: '?zoom=year' }, 'month')).toBe(
      '/p/h/library',
    );
  });
});
