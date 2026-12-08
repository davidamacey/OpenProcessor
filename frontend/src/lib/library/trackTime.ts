/**
 * Moments on a track, as pure functions: the slider's fraction as a time, the served point a
 * time falls on, and a time written for the person. The marker always sits on a point the
 * server served; nothing is interpolated between points.
 */
import type { TrackPoint } from '$contracts/ts/libraryWire';

/** Slider resolution: a track is cut into this many steps. */
export const SLIDER_STEPS = 1000;

/** The moment `fraction` (0 to 1) of the way from `from` to `to`, in whole milliseconds. */
export function timeAt(from: number, to: number, fraction: number): number {
  return Math.round(from + (to - from) * fraction);
}

/** The index of the last point at or before `ms` (the first point before the track starts);
 *  -1 when there are no points. The points are in time order, as served. */
export function pointIndexAt(points: readonly TrackPoint[], ms: number): number {
  if (points.length === 0) return -1;
  let lo = 0;
  let hi = points.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (Date.parse(points[mid]!.t_utc) <= ms) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

const UTC = new Intl.DateTimeFormat(undefined, {
  dateStyle: 'medium',
  timeStyle: 'short',
  timeZone: 'UTC',
});

/** A moment as a date and time in the person's locale, in UTC (the track's own clock). */
export function formatUtc(ms: number): string {
  return UTC.format(ms);
}

/** The span of a track in UTC: one moment when both ends read the same, so a track of a few
 *  seconds is not "10:00 to 10:00". */
export function formatRange(from: number, to: number): string {
  const a = formatUtc(from);
  const b = formatUtc(to);
  return a === b ? `${a} UTC` : `${a} to ${b} UTC`;
}
