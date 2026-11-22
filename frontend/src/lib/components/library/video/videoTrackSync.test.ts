import { describe, expect, it } from 'vitest';
import type { VideoTrackPoint, VideoTrackSegment } from '$contracts/ts/libraryWire';
import {
  clampSeek,
  momentAt,
  playedLine,
  positionAt,
  projectTrack,
  type ProjectedPoint,
} from './videoTrackSync';

const pt = (t_s: number, lat: number, lon: number): VideoTrackPoint => ({
  t_s,
  lat,
  lon,
  alt_m: null,
  speed_mps: null,
  heading_deg: null,
});
const seg = (...points: VideoTrackPoint[]): VideoTrackSegment => ({ points });

// Two segments with a gap between 40 s and 100 s; points 20 s apart (a sparse line).
const segments = [
  seg(pt(0, 10, 20), pt(20, 12, 24), pt(40, 12, 28)),
  seg(pt(100, 20, 30), pt(120, 22, 30)),
];

describe('positionAt', () => {
  it('interpolates linearly between the two served points around the moment', () => {
    expect(positionAt(segments, 10, true)).toEqual({ lat: 11, lon: 22, fix: 'on' });
    expect(positionAt(segments, 30, true)).toEqual({ lat: 12, lon: 26, fix: 'on' });
  });

  it('sits on the last point at or before the moment without interpolation', () => {
    expect(positionAt(segments, 10, false)).toEqual({ lat: 10, lon: 20, fix: 'on' });
    expect(positionAt(segments, 20, false)).toEqual({ lat: 12, lon: 24, fix: 'on' });
  });

  it('is exactly on a served point at its own moment, with or without interpolation', () => {
    expect(positionAt(segments, 20, true)).toEqual({ lat: 12, lon: 24, fix: 'on' });
    expect(positionAt(segments, 120, true)).toEqual({ lat: 22, lon: 30, fix: 'on' });
  });

  it('keeps the last fix with fix none in a gap, never interpolating across it', () => {
    expect(positionAt(segments, 70, true)).toEqual({ lat: 12, lon: 28, fix: 'none' });
    expect(positionAt(segments, 70, false)).toEqual({ lat: 12, lon: 28, fix: 'none' });
  });

  it('keeps the last fix after the last segment and the first before the first', () => {
    expect(positionAt(segments, 500, true)).toEqual({ lat: 22, lon: 30, fix: 'none' });
    expect(positionAt(segments, -5, true)).toEqual({ lat: 10, lon: 20, fix: 'none' });
  });

  it('has no position without any point', () => {
    expect(positionAt([], 3, true)).toBeNull();
    expect(positionAt([seg()], 3, true)).toBeNull();
  });
});

describe('momentAt', () => {
  // One segment, a straight line along x with points 20 s apart.
  const line: ProjectedPoint[] = [
    { t_s: 0, x: 0, y: 0, segment: 0 },
    { t_s: 20, x: 100, y: 0, segment: 0 },
    { t_s: 40, x: 200, y: 0, segment: 0 },
    { t_s: 100, x: 500, y: 0, segment: 1 },
    { t_s: 120, x: 600, y: 0, segment: 1 },
  ];

  it('returns a moment between two sparse points when interpolating', () => {
    expect(momentAt(line, 50, 30, true)).toBeCloseTo(10, 6);
    expect(momentAt(line, 150, -4, true)).toBeCloseTo(30, 6);
  });

  it('snaps to the moment of the nearest served point without interpolation', () => {
    expect(momentAt(line, 50, 30, false)).toBe(0);
    expect(momentAt(line, 140, 5, false)).toBe(20);
    expect(momentAt(line, 590, 0, false)).toBe(120);
  });

  it('never draws a piece across the gap between two segments', () => {
    const t = momentAt(line, 350, 0, true);
    expect(t).not.toBeNull();
    expect(t! <= 40 || t! >= 100).toBe(true);
  });

  it('clamps to the ends of the line and handles a one-point segment', () => {
    expect(momentAt(line, -50, 0, true)).toBe(0);
    expect(momentAt(line, 900, 0, true)).toBe(120);
    expect(momentAt([{ t_s: 7, x: 1, y: 1, segment: 0 }], 9, 9, true)).toBe(7);
  });

  it('has no moment on an empty line', () => {
    expect(momentAt([], 0, 0, true)).toBeNull();
    expect(momentAt([], 0, 0, false)).toBeNull();
  });
});

describe('projectTrack', () => {
  it('projects every served point once, keeping its moment and segment', () => {
    const out = projectTrack(segments, (lat, lon) => ({ x: lon, y: lat }));
    expect(out).toHaveLength(5);
    expect(out[0]).toEqual({ t_s: 0, x: 20, y: 10, segment: 0 });
    expect(out[3]).toEqual({ t_s: 100, x: 30, y: 20, segment: 1 });
  });
});

describe('clampSeek', () => {
  it('clamps to zero, the duration and the part that is ready', () => {
    expect(clampSeek(-3, 100, null)).toBe(0);
    expect(clampSeek(150, 100, null)).toBe(100);
    expect(clampSeek(80, 100, 30)).toBe(30);
    expect(clampSeek(20, 100, 30)).toBe(20);
  });

  it('copes with an unknown duration and a non-number', () => {
    expect(clampSeek(500, null, null)).toBe(500);
    expect(clampSeek(Number.NaN, 100, null)).toBe(0);
  });
});

describe('playedLine', () => {
  it('keeps the points up to the moment, per segment, dropping a segment not reached', () => {
    expect(playedLine(segments, 30).map((s) => s.map((p) => p.t_s))).toEqual([[0, 20]]);
    expect(playedLine(segments, 110).map((s) => s.map((p) => p.t_s))).toEqual([
      [0, 20, 40],
      [100],
    ]);
  });

  it('is empty before the first point', () => {
    expect(playedLine(segments, -1)).toEqual([]);
  });
});
