import { describe, expect, it } from 'vitest';
import { LibrarySelection } from '$lib/library/librarySelection.svelte';
import { NO_FILTER } from '$lib/library/timelineStore.svelte';

const bucket = (key: string, count: number) => ({
  key,
  label: key,
  short_label: key,
  noun: 'photo',
  count,
  first_taken_local: null,
  last_taken_local: null,
});
// Three months, newest first; the middle one is not loaded.
const loaded: Record<string, string[]> = {
  m1: ['a1', 'a2', 'a3'],
  m3: ['c1', 'c2'],
};
const source = {
  buckets: [bucket('m1', 3), bucket('m2', 500), bucket('m3', 2)],
  photosOf: (key: string) => loaded[key] ?? null,
};
const p = (id: string) => ({ id, month: id.startsWith('a') ? 'm1' : 'm3' });

describe('LibrarySelection', () => {
  it('turns single photos on and off and counts them', () => {
    const sel = new LibrarySelection(source);
    sel.toggle(p('a1'));
    sel.toggle(p('a2'));
    sel.toggle(p('a1'));
    expect(sel.has(p('a2'))).toBe(true);
    expect(sel.has(p('a1'))).toBe(false);
    expect(sel.count).toBe(1);
  });

  it('takes a range inside a month', () => {
    const sel = new LibrarySelection(source);
    sel.toggle(p('a3'));
    sel.extendTo(p('a1'));
    expect(['a1', 'a2', 'a3'].every((id) => sel.has(p(id)))).toBe(true);
    expect(sel.count).toBe(3);
  });

  it('takes the months a range passes over whole, without their ids', () => {
    const sel = new LibrarySelection(source);
    sel.toggle(p('a2'));
    sel.extendTo(p('c1'));
    expect(sel.months.has('m2')).toBe(true);
    expect(sel.count).toBe(2 + 500 + 1);
    expect(sel.parts(NO_FILTER)).toEqual([
      { image_ids: ['a2', 'a3', 'c1'], filter: NO_FILTER, buckets: ['m2'] },
    ]);
  });

  it('sends only single photos as one part without a filter', () => {
    const sel = new LibrarySelection(source);
    sel.toggle(p('a1'));
    sel.toggle(p('c2'));
    expect(sel.parts(NO_FILTER)).toEqual([
      { image_ids: ['a1', 'c2'], filter: null, buckets: null },
    ]);
  });

  it('sends only months as one part without ids', () => {
    const sel = new LibrarySelection(source);
    sel.toggleMonth('m3');
    sel.toggleMonth('m1');
    expect(sel.parts(NO_FILTER)).toEqual([
      { image_ids: null, filter: NO_FILTER, buckets: ['m1', 'm3'] },
    ]);
  });

  it('sends nothing for an empty selection', () => {
    expect(new LibrarySelection(source).parts(NO_FILTER)).toEqual([]);
  });

  it('chooses a month from its heading, and turning one photo off keeps the rest', () => {
    const sel = new LibrarySelection(source);
    sel.toggle(p('a1'));
    sel.toggleMonth('m1');
    expect(sel.count).toBe(3);
    sel.toggle(p('a2'));
    expect(sel.months.has('m1')).toBe(false);
    expect(sel.has(p('a1'))).toBe(true);
    expect(sel.has(p('a2'))).toBe(false);
    expect(sel.count).toBe(2);
  });

  it('selects every month and clears', () => {
    const sel = new LibrarySelection(source);
    sel.selectAll();
    expect(sel.count).toBe(505);
    expect(sel.parts(NO_FILTER)).toEqual([
      { image_ids: null, filter: NO_FILTER, buckets: ['m1', 'm2', 'm3'] },
    ]);
    sel.clear();
    expect(sel.empty).toBe(true);
  });

  it('sends at most 5,000 ids in one request', () => {
    const many = Array.from({ length: 5001 }, (_, i) => `x${i}`);
    const sel = new LibrarySelection({
      buckets: [bucket('m', 5001)],
      photosOf: () => many,
    });
    sel.toggle({ id: 'x0', month: 'm' });
    sel.extendTo({ id: 'x5000', month: 'm' });
    expect(sel.parts(NO_FILTER).map((part) => part.image_ids?.length)).toEqual([5000, 1]);
  });

  it('puts the months on the first part when the ids need more than one', () => {
    const many = Array.from({ length: 5001 }, (_, i) => `x${i}`);
    const sel = new LibrarySelection({
      buckets: [bucket('m', 5001), bucket('n', 40)],
      photosOf: (key) => (key === 'm' ? many : null),
    });
    sel.toggle({ id: 'x0', month: 'm' });
    sel.extendTo({ id: 'x5000', month: 'm' });
    sel.toggleMonth('n');
    const parts = sel.parts(NO_FILTER);
    expect(parts.map((part) => part.image_ids?.length)).toEqual([5000, 1]);
    expect(parts[0]).toMatchObject({ filter: NO_FILTER, buckets: ['n'] });
    expect(parts[1]).toMatchObject({ filter: null, buckets: null });
  });
});
