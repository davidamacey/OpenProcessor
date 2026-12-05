import { describe, expect, it } from 'vitest';
import {
  FACES_AT_ONCE,
  FaceSelection,
} from '$lib/components/library/people/faceSelection.svelte';

const ids = (n: number): string[] => Array.from({ length: n }, (_, i) => `f${i + 1}`);

function make(total = 100) {
  return new FaceSelection(
    () => total,
    () => ({ source: 'suggestions', state: null }),
  );
}

describe('FaceSelection', () => {
  it('toggles one face and counts it', () => {
    const s = make();
    s.toggle('f2');
    expect(s.has('f2')).toBe(true);
    expect(s.count).toBe(1);
    s.toggle('f2');
    expect(s.has('f2')).toBe(false);
    expect(s.empty).toBe(true);
  });

  it('shift selects the range from the last face toggled, in either direction', () => {
    const s = make();
    const order = ids(10);
    s.press('f3', { shiftKey: false }, order);
    s.press('f6', { shiftKey: true }, order);
    expect([...order].filter((i) => s.has(i))).toEqual(['f3', 'f4', 'f5', 'f6']);
    s.press('f9', { shiftKey: false }, order);
    s.press('f7', { shiftKey: true }, order);
    expect(s.count).toBe(7);
    expect(s.has('f8')).toBe(true);
  });

  it('a shift press with no anchor selects just that face', () => {
    const s = make();
    s.press('f4', { shiftKey: true }, ids(10));
    expect(s.count).toBe(1);
  });

  it('extends from the focused face to its neighbour', () => {
    const s = make();
    const order = ids(5);
    s.toggle('f2');
    s.extendTo('f3', order);
    s.extendTo('f4', order);
    expect([...order].filter((i) => s.has(i))).toEqual(['f2', 'f3', 'f4']);
  });

  it('selects the loaded faces, then every face of the list by its filter', () => {
    const s = make(250);
    s.selectLoaded(ids(60));
    expect(s.count).toBe(60);
    expect(s.whole).toBe(false);
    s.selectAll();
    expect(s.whole).toBe(true);
    expect(s.count).toBe(250);
    expect(s.has('f999')).toBe(true);
  });

  it('turning a face off inside a whole-list selection is an exception, counted off', () => {
    const s = make(250);
    s.selectAll();
    s.toggle('f7');
    expect(s.has('f7')).toBe(false);
    expect(s.count).toBe(249);
    expect(s.batch()).toEqual({
      select: { source: 'suggestions', state: null, except_face_ids: ['f7'] },
    });
    s.toggle('f7');
    expect(s.count).toBe(250);
  });

  it('sends ids for a chosen few and the filter for a whole list, with the count seen', () => {
    const s = make(250);
    s.toggle('f1');
    s.toggle('f2');
    expect(s.batch()).toEqual({ face_ids: ['f1', 'f2'] });
    s.selectAll();
    expect(s.batch({ dry_run: true })).toEqual({
      select: { source: 'suggestions', state: null, except_face_ids: [] },
      dry_run: true,
    });
    expect(s.batch({ expected_count: 250 })).toMatchObject({ expected_count: 250 });
  });

  it('is refused above the most faces one act takes, with a reason', () => {
    const s = make(FACES_AT_ONCE + 1);
    expect(s.tooMany).toBeNull();
    s.selectAll();
    expect(s.tooMany).toMatch(/5,000/);
    const few = make(100);
    few.selectAll();
    expect(few.tooMany).toBeNull();
  });

  it('clear drops everything, whole-list included', () => {
    const s = make();
    s.selectAll();
    s.toggle('f1');
    s.clear();
    expect(s.empty).toBe(true);
    expect(s.whole).toBe(false);
    expect(s.count).toBe(0);
  });

  it('forgets the faces an act took off the list', () => {
    const s = make(100);
    s.toggle('f1');
    s.toggle('f2');
    s.forget(['f1']);
    expect([...s.chosen]).toEqual(['f2']);
  });
});
