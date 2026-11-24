import { describe, expect, it } from 'vitest';
import type { TimelineDocument, TimelineShot } from '$contracts/ts/libraryWire';
import {
  cropPlacement,
  frameAt,
  isWholePhoto,
  totalDuration,
  type Layer,
} from './timelineFrames';

const RECT_A = { from: [0, 0, 1, 1], to: [0.1, 0.1, 0.9, 0.9] };

function shot(
  i: number,
  start: number,
  duration: number,
  over: Partial<TimelineShot> = {},
) {
  return {
    image_id: `p${i}`,
    start_s: start,
    duration_s: duration,
    transition: 'cut',
    transition_s: 0,
    motion: RECT_A,
    chapter_title: null,
    caption: null,
    ...over,
  } as TimelineShot;
}

function doc(
  items: TimelineShot[],
  over: Partial<TimelineDocument> = {},
): TimelineDocument {
  return {
    version: 1,
    preset: 'landscape_1080p',
    fps: 30,
    music: null,
    title_card: { title: 'Lisbon', subtitle: null, duration_s: 3 },
    items,
    end_card: { lines: ['Music: Dawn'], duration_s: 2 },
    ...over,
  } as TimelineDocument;
}

const kinds = (layers: Layer[]) => layers.map((l) => l.kind);

describe('the length of the slideshow', () => {
  it('is the end of the last shot plus the end card, from the served times', () => {
    expect(totalDuration(doc([shot(0, 3, 2), shot(1, 5, 2.5)]))).toBeCloseTo(9.5);
  });

  it('is the title card alone when there are no shots and no end card', () => {
    expect(totalDuration(doc([], { end_card: null }))).toBe(3);
  });
});

describe('what is on screen at a time', () => {
  const d = doc([shot(0, 3, 2), shot(1, 5, 2)]);

  it('shows the title card first, the shots at their served times, then the end card', () => {
    expect(kinds(frameAt(d, 1).layers)).toEqual(['title']);
    const first = frameAt(d, 4).layers[0] as Extract<Layer, { kind: 'shot' }>;
    expect(first).toMatchObject({ kind: 'shot', index: 0, opacity: 1 });
    expect(first.progress).toBeCloseTo(0.5);
    expect(frameAt(d, 5).layers[0]).toMatchObject({
      kind: 'shot',
      index: 1,
      progress: 0,
    });
    expect(kinds(frameAt(d, 7).layers)).toEqual(['end']);
    expect(kinds(frameAt(d, 999).layers)).toEqual(['end']);
  });

  it('holds the last shot when there is no end card', () => {
    const f = frameAt(doc([shot(0, 3, 2)], { end_card: null }), 5);
    expect(f.layers[0]).toMatchObject({ kind: 'shot', index: 0, progress: 1 });
  });

  it('crosses from the shot before during the first seconds of a dissolve', () => {
    const d2 = doc([
      shot(0, 3, 2),
      shot(1, 5, 2, { transition: 'dissolve', transition_s: 0.5 }),
    ]);
    const f = frameAt(d2, 5.25);
    expect(f.layers).toHaveLength(2);
    expect(f.layers[0]).toMatchObject({
      kind: 'shot',
      index: 0,
      progress: 1,
      opacity: 1,
    });
    expect(f.layers[1]).toMatchObject({ kind: 'shot', index: 1 });
    expect((f.layers[1] as { opacity: number }).opacity).toBeCloseTo(0.5);
    expect(frameAt(d2, 5.6).layers).toHaveLength(1);
  });

  it('crosses from the title card into the first shot', () => {
    const d2 = doc([shot(0, 3, 2, { transition: 'dissolve', transition_s: 1 })]);
    expect(kinds(frameAt(d2, 3.5).layers)).toEqual(['title', 'shot']);
  });

  it('plays a cut as one layer', () => {
    expect(frameAt(d, 5.1).layers).toHaveLength(1);
  });
});

describe('a photo whose motion does not match the output shape', () => {
  const landscape = 16 / 9;

  it('is shown whole when a rectangle has another shape than the preset', () => {
    // a 4:3 photo cut by the full-frame rectangle is 4:3, not 16:9
    expect(isWholePhoto({ from: [0, 0, 1, 1], to: [0, 0, 1, 1] }, landscape, 4 / 3)).toBe(
      true,
    );
  });

  it('is cropped when both rectangles have the shape of the preset', () => {
    // a 16:9 photo: any rectangle of equal width and height shares are 16:9
    expect(
      isWholePhoto({ from: [0, 0, 1, 1], to: [0.1, 0.1, 0.9, 0.9] }, landscape, 16 / 9),
    ).toBe(false);
  });

  it('is shown whole when one of the two rectangles differs', () => {
    expect(
      isWholePhoto({ from: [0, 0, 1, 1], to: [0, 0, 0.5, 1] }, landscape, 16 / 9),
    ).toBe(true);
  });

  it('is shown whole when the photo shape is not known', () => {
    expect(isWholePhoto(RECT_A as TimelineShot['motion'], landscape, null)).toBe(true);
  });
});

describe('where the picture sits so the rectangle fills the frame', () => {
  it('fills the frame with the whole picture for the full rectangle', () => {
    expect(cropPlacement({ from: [0, 0, 1, 1], to: [0, 0, 1, 1] }, 0.5)).toEqual({
      left: 0,
      top: 0,
      width: 100,
      height: 100,
    });
  });

  it('moves from the start rectangle to the end rectangle with progress', () => {
    const m = { from: [0, 0, 1, 1], to: [0.5, 0.5, 1, 1] } as TimelineShot['motion'];
    const end = cropPlacement(m, 1);
    expect(end).toEqual({ left: -100, top: -100, width: 200, height: 200 });
    const mid = cropPlacement(m, 0.5);
    expect(mid.width).toBeCloseTo(100 / 0.75);
    expect(mid.left).toBeCloseTo(-100 * (0.25 / 0.75));
  });
});
