import { describe, expect, it } from 'vitest';
import { sortOf, vehicleDetail, vehiclePath } from './vehiclesView';

describe('the facts under a vehicle', () => {
  it('counts the photos and says when the vehicle was last seen', () => {
    expect(
      vehicleDetail({ count: 12, count_capped: false, last_seen: '2024-06-03' }),
    ).toBe('12 photos · last seen Jun 3, 2024');
  });

  it('says one photo in the singular and leaves out a date nobody has', () => {
    expect(vehicleDetail({ count: 1, count_capped: false, last_seen: null })).toBe(
      '1 photo',
    );
  });

  it('shows a capped count as more than the cap', () => {
    expect(vehicleDetail({ count: 10000, count_capped: true, last_seen: null })).toMatch(
      /^10,000\+ photos$/,
    );
  });
});

describe('the address of a vehicle and its sort', () => {
  it('encodes the id into the path', () => {
    expect(vehiclePath('a/b c')).toBe('/library/vehicles/a%2Fb%20c');
  });

  it('knows count and last seen, and falls back to count', () => {
    expect(sortOf('last_seen')).toBe('last_seen');
    expect(sortOf('count')).toBe('count');
    expect(sortOf('colour')).toBe('count');
  });
});
