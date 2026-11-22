/**
 * Where the marker is for a moment of a video, and which moment a spot on the map is, as pure
 * functions over the served route (`VideoTrack`). The marker always sits on the served line: it
 * is placed between two served points only when the server says to interpolate, and never across
 * a gap between segments. Nothing is decided here that the server serves.
 */
import type { VideoTrackPoint, VideoTrackSegment } from '$contracts/ts/libraryWire';

/** `on`: the moment is inside a segment; `none`: it is in a gap or outside the route (the last fix is kept). */
export interface PositionAt {
  lat: number;
  lon: number;
  fix: 'on' | 'none';
}

/** A served point on the screen: its moment, where the map draws it and the segment it belongs to. */
export interface ProjectedPoint {
  t_s: number;
  x: number;
  y: number;
  segment: number;
}

/** The index of the last point at or before `t` (-1 when `t` is before the first). Points are in time order. */
function lastAtOrBefore(points: readonly VideoTrackPoint[], t: number): number {
  let lo = 0;
  let hi = points.length - 1;
  let found = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (points[mid]!.t_s <= t) {
      found = mid;
      lo = mid + 1;
    } else hi = mid - 1;
  }
  return found;
}

function at(point: VideoTrackPoint, fix: PositionAt['fix']): PositionAt {
  return { lat: point.lat, lon: point.lon, fix };
}

/**
 * The marker for moment `t`. Inside a segment: the point between the two served points around `t`
 * when `interpolate`, else the last served point at or before `t`. Outside every segment: the last
 * fix (the first point before the route starts), with `fix: 'none'`. Null when the route has no point.
 */
export function positionAt(
  segments: readonly VideoTrackSegment[],
  t: number,
  interpolate: boolean,
): PositionAt | null {
  let last: VideoTrackPoint | null = null;
  for (const { points } of segments) {
    if (points.length === 0) continue;
    const first = points[0]!;
    if (t < first.t_s) return last ? at(last, 'none') : at(first, 'none');
    const i = lastAtOrBefore(points, t);
    const here = points[i]!;
    const next = points[i + 1];
    if (next) {
      if (!interpolate || here.t_s === t) return at(here, 'on');
      const f = (t - here.t_s) / (next.t_s - here.t_s);
      return {
        lat: here.lat + (next.lat - here.lat) * f,
        lon: here.lon + (next.lon - here.lon) * f,
        fix: 'on',
      };
    }
    if (here.t_s === t) return at(here, 'on');
    last = here;
  }
  return last ? at(last, 'none') : null;
}

/** The served points on the screen, in route order; run once per map move, not per drag step. */
export function projectTrack(
  segments: readonly VideoTrackSegment[],
  project: (lat: number, lon: number) => { x: number; y: number },
): ProjectedPoint[] {
  const out: ProjectedPoint[] = [];
  segments.forEach((s, segment) => {
    for (const p of s.points) out.push({ t_s: p.t_s, ...project(p.lat, p.lon), segment });
  });
  return out;
}

function distanceSquared(ax: number, ay: number, bx: number, by: number): number {
  return (ax - bx) ** 2 + (ay - by) ** 2;
}

/**
 * The moment a spot of the map stands for. With `interpolate`: the nearest position on the drawn
 * line between two neighbouring served points of one segment, the moment linear along that piece.
 * Without: the moment of the nearest served point. Null when there is no point.
 */
export function momentAt(
  projected: readonly ProjectedPoint[],
  x: number,
  y: number,
  interpolate: boolean,
): number | null {
  let best: number | null = null;
  let bestD = Number.POSITIVE_INFINITY;
  for (let i = 0; i < projected.length; i++) {
    const a = projected[i]!;
    const b = projected[i + 1];
    if (!interpolate || !b || b.segment !== a.segment) {
      const d = distanceSquared(x, y, a.x, a.y);
      if (d < bestD) {
        bestD = d;
        best = a.t_s;
      }
      continue;
    }
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const len2 = dx * dx + dy * dy;
    const u =
      len2 === 0 ? 0 : Math.min(1, Math.max(0, ((x - a.x) * dx + (y - a.y) * dy) / len2));
    const d = distanceSquared(x, y, a.x + dx * u, a.y + dy * u);
    if (d < bestD) {
      bestD = d;
      best = a.t_s + (b.t_s - a.t_s) * u;
    }
  }
  return best;
}

/** A seek target held to the video: not before 0, not past the duration, not past the part a transcode has ready. */
export function clampSeek(
  t: number,
  duration: number | null,
  readyS: number | null,
): number {
  if (!Number.isFinite(t)) return 0;
  return Math.max(0, Math.min(t, duration ?? Infinity, readyS ?? Infinity));
}

/** The part of the route already played: per segment the points with `t_s <= t`; a segment not reached is left out. */
export function playedLine(
  segments: readonly VideoTrackSegment[],
  t: number,
): VideoTrackPoint[][] {
  const out: VideoTrackPoint[][] = [];
  for (const { points } of segments) {
    const upTo = lastAtOrBefore(points, t);
    if (upTo >= 0) out.push(points.slice(0, upTo + 1));
  }
  return out;
}
