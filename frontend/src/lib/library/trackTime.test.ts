import { describe, expect, it } from 'vitest';
import type { TrackPoint } from '$contracts/ts/libraryWire';
import { formatRange, formatUtc, pointIndexAt, timeAt } from '$lib/library/trackTime';

const at = (t: string, lat = 38.7): TrackPoint => ({
  t_utc: t,
  lat,
  lon: -9.1,
  alt_m: null,
  speed_mps: null,
});
const POINTS = [
  at('2019-06-14T08:00:00Z'),
  at('2019-06-14T09:00:00Z'),
  at('2019-06-14T12:00:00Z'),
  at('2019-06-14T17:00:00Z'),
];
const ms = (t: string) => Date.parse(t);

describe('finding the served point for a moment of a track', () => {
  it('takes the last point at or before the moment', () => {
    expect(pointIndexAt(POINTS, ms('2019-06-14T09:00:00Z'))).toBe(1);
    expect(pointIndexAt(POINTS, ms('2019-06-14T11:59:59Z'))).toBe(1);
    expect(pointIndexAt(POINTS, ms('2019-06-14T12:00:01Z'))).toBe(2);
  });

  it('stays on the first point before the track and the last point after it', () => {
    expect(pointIndexAt(POINTS, ms('2019-06-14T07:00:00Z'))).toBe(0);
    expect(pointIndexAt(POINTS, ms('2019-06-15T00:00:00Z'))).toBe(3);
  });

  it('has no point for no points', () => {
    expect(pointIndexAt([], 0)).toBe(-1);
  });

  it('turns a slider fraction into a moment between the two ends', () => {
    const from = ms('2019-06-14T08:00:00Z');
    const to = ms('2019-06-14T18:00:00Z');
    expect(timeAt(from, to, 0)).toBe(from);
    expect(timeAt(from, to, 1)).toBe(to);
    expect(timeAt(from, to, 0.5)).toBe(ms('2019-06-14T13:00:00Z'));
  });

  it('writes a moment as a date and a time in UTC', () => {
    expect(formatUtc(ms('2019-06-14T08:05:00Z'))).toMatch(/2019.*8:05|8:05.*2019/);
  });

  it('writes a range with its clock, and a single moment once when the ends are the same', () => {
    const a = ms('2019-06-14T08:05:00Z');
    const b = ms('2019-06-14T09:30:00Z');
    expect(formatRange(a, b)).toBe(`${formatUtc(a)} to ${formatUtc(b)} UTC`);
    expect(formatRange(a, a)).toBe(`${formatUtc(a)} UTC`);
    expect(formatRange(a, a + 20_000)).toBe(`${formatUtc(a)} UTC`);
  });
});
