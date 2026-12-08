import { describe, expect, it } from 'vitest';
import { timelineShift } from './timelineShift';

describe('timelineShift', () => {
  // lead_video_only.mp4: a picture that starts after an empty edit of 0.5 s and plays 0.5 s; the
  // tracks cover 1.0 s of the container's timeline, FFmpeg's duration is 0.5 s.
  it('shifts by the start when the element counts the empty part (duration includes it)', () => {
    expect(timelineShift(0.5, 1.0, 1.0)).toBe(0.5);
  });

  it('does not shift when the element starts at the first frame (duration without the start)', () => {
    expect(timelineShift(0.5, 1.0, 0.5)).toBe(0);
  });

  it('does not shift a copy whose duration is not known yet or has no start', () => {
    expect(timelineShift(0.5, 1.0, Number.POSITIVE_INFINITY)).toBe(0);
    expect(timelineShift(0.5, 1.0, Number.NaN)).toBe(0);
    expect(timelineShift(0, 100, 100)).toBe(0);
  });

  it('does not shift a file whose boxes were not read or whose length is not known', () => {
    expect(timelineShift(null, 1.0, 1.0)).toBe(0);
    expect(timelineShift(0.5, null, 1.0)).toBe(0);
  });

  it('decides a long video by the nearer duration', () => {
    expect(timelineShift(2.4, 600, 599.9)).toBe(2.4);
    expect(timelineShift(2.4, 600, 597.7)).toBe(0);
  });
});
