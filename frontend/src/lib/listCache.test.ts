import { beforeEach, describe, expect, it } from 'vitest';
import { setScopedPrefix } from '$lib/api';
import { ListCache, listCache, listKey } from './listCache';
import { resetForProjectChange } from './projectChange';

const entry = (rows: string[], scrollTop = 0) => ({
  rows,
  nextCursor: null,
  total: rows.length,
  totalCapped: false,
  totalUnknown: false,
  firstIndex: 0,
  scrollTop,
});

describe('listKey', () => {
  it('names the project, the list route and the query, whatever order the query is written in', () => {
    setScopedPrefix('/curation/projects/a');
    const a = listKey('/library/people', { sort: 'name', q: 'x' });
    expect(listKey('/library/people', { q: 'x', sort: 'name' })).toBe(a);
    expect(listKey('/library/people', { sort: 'name' })).not.toBe(a);
    setScopedPrefix('/curation/projects/b');
    expect(listKey('/library/people', { sort: 'name', q: 'x' })).not.toBe(a);
  });

  it('leaves out a query value that is null or undefined, as the request does', () => {
    setScopedPrefix('/curation/projects/a');
    expect(listKey('/r', { a: null, b: undefined, c: 'x' })).toBe(
      listKey('/r', { c: 'x' }),
    );
  });
});

describe('ListCache', () => {
  it('keeps the rows and the scroll position of a list for the next visit', () => {
    const cache = new ListCache(3, 100);
    cache.put('k', entry(['a', 'b'], 120));
    expect(cache.get<string>('k')!.rows).toEqual(['a', 'b']);
    expect(cache.get<string>('k')!.scrollTop).toBe(120);
  });

  it('keeps only the few lists last used: the least recently used one goes first', () => {
    const cache = new ListCache(2, 100);
    cache.put('a', entry(['1']));
    cache.put('b', entry(['2']));
    cache.get('a'); // a is now the most recent
    cache.put('c', entry(['3']));
    expect(cache.get('b')).toBeUndefined();
    expect(cache.get('a')).toBeDefined();
    expect(cache.get('c')).toBeDefined();
    expect(cache.size).toBe(2);
  });

  it('does not keep a list longer than the row bound, and drops the older copy of it', () => {
    const cache = new ListCache(3, 3);
    cache.put('k', entry(['a']));
    cache.put('k', entry(['a', 'b', 'c', 'd']));
    expect(cache.get('k')).toBeUndefined();
  });

  it('remembers only the scroll of a list it holds', () => {
    const cache = new ListCache(3, 100);
    cache.setScroll('nothing', 50);
    expect(cache.get('nothing')).toBeUndefined();
    cache.put('k', entry(['a']));
    cache.setScroll('k', 77);
    expect(cache.get('k')!.scrollTop).toBe(77);
  });

  it('forgets one list when told to', () => {
    const cache = new ListCache(3, 100);
    cache.put('k', entry(['a']));
    cache.forget('k');
    expect(cache.get('k')).toBeUndefined();
  });

  it('is emptied when the project changes: no list of one project shows in another', () => {
    listCache.put('k', entry(['a']));
    resetForProjectChange();
    expect(listCache.get('k')).toBeUndefined();
  });

  beforeEach(() => listCache.clear());
});
