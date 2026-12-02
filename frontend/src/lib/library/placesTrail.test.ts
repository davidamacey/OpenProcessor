import { describe, expect, it } from 'vitest';
import {
  drillInto,
  landmarksOf,
  placesQueryOf,
  trailOf,
  trailSearch,
} from '$lib/library/placesTrail';

const PT = { key: 'country:PT', name: 'Portugal' };
const LISBON = { key: 'admin1:PT.14', name: 'Lisbon' };

describe('the place trail in the address', () => {
  it('reads the steps in order, name after the key', () => {
    const params = new URLSearchParams(
      'in=country:PT~Portugal&in=admin1:PT.14~Lisbon&view=map',
    );
    expect(trailOf(params)).toEqual([PT, LISBON]);
  });

  it('keeps a name that holds the separator', () => {
    const params = new URLSearchParams({ in: 'locality:1~Ponta~Delgada' });
    expect(trailOf(params)).toEqual([{ key: 'locality:1', name: 'Ponta~Delgada' }]);
  });

  it('drops a step with no name and stops at the deepest level', () => {
    const params = new URLSearchParams(
      'in=country:PT&in=country:ES~Spain&in=admin1:ES.1~Aragon&in=locality:1~Zaragoza',
    );
    expect(trailOf(params).map((s) => s.key)).toEqual(['country:ES', 'admin1:ES.1']);
  });

  it('asks for countries with no trail, and for the next level inside the last step', () => {
    expect(placesQueryOf([])).toEqual({ level: 'country', parent: null });
    expect(placesQueryOf([PT])).toEqual({ level: 'admin1', parent: 'country:PT' });
    expect(placesQueryOf([PT, LISBON])).toEqual({
      level: 'locality',
      parent: 'admin1:PT.14',
    });
  });

  it('writes a trail back, and drilling adds one step', () => {
    expect(trailSearch([PT, LISBON])).toBe(
      'in=country%3APT~Portugal&in=admin1%3APT.14~Lisbon',
    );
    expect(drillInto([PT], LISBON)).toEqual([PT, LISBON]);
  });

  it('cannot drill below a locality', () => {
    const locality = { key: 'locality:1', name: 'Belem' };
    expect(drillInto([PT, LISBON], locality)).toBeNull();
  });
});

describe('the landmark list in the address', () => {
  // A landmark key is the server's opaque string: nothing here reads inside it.
  const BELEM = {
    key: 'point:08f2a1c9-0000-4000-8000-00000000b3e1',
    name: 'Belem Tower',
  };

  it('is on only when the address asks for it', () => {
    expect(landmarksOf(new URLSearchParams('in=country:PT~Portugal'))).toBe(false);
    expect(landmarksOf(new URLSearchParams('list=landmarks'))).toBe(true);
    expect(landmarksOf(new URLSearchParams('list=anything'))).toBe(false);
  });

  it('asks for the landmarks inside the last step, or all of them with no step', () => {
    expect(placesQueryOf([], true)).toEqual({ level: 'point', parent: null });
    expect(placesQueryOf([PT], true)).toEqual({ level: 'point', parent: 'country:PT' });
    expect(placesQueryOf([PT, LISBON], true)).toEqual({
      level: 'point',
      parent: 'admin1:PT.14',
    });
  });

  it('writes the choice back after the trail', () => {
    expect(trailSearch([PT], true)).toBe('in=country%3APT~Portugal&list=landmarks');
    expect(trailSearch([], true)).toBe('list=landmarks');
    expect(trailSearch([PT])).toBe('in=country%3APT~Portugal');
  });

  it('never drills into a landmark', () => {
    expect(drillInto([PT], BELEM, true)).toBeNull();
    expect(drillInto([], BELEM, true)).toBeNull();
  });
});
