import { describe, expect, it } from 'vitest';
import type { TimelineDocument, TimelineShot } from '$contracts/ts/libraryWire';
import {
  cropTransform,
  frameAt,
  isWholePhoto,
  totalDuration,
  type Layer,
} from './timelineFrames';

const RECT_A = { from: [0, 0, 1, 1], to: [0.1, 0.1, 0.9, 0.9], kind: 'push_in' };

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
    chapter_card_s: null,
    caption: null,
    split: null,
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
    expect(
      isWholePhoto(
        { from: [0, 0, 1, 1], to: [0, 0, 1, 1], kind: 'still' },
        landscape,
        4 / 3,
      ),
    ).toBe(true);
  });

  it('is cropped when both rectangles have the shape of the preset', () => {
    // a 16:9 photo: any rectangle of equal width and height shares are 16:9
    expect(
      isWholePhoto(
        { from: [0, 0, 1, 1], to: [0.1, 0.1, 0.9, 0.9], kind: 'push_in' },
        landscape,
        16 / 9,
      ),
    ).toBe(false);
  });

  it('is shown whole when one of the two rectangles differs', () => {
    expect(
      isWholePhoto(
        { from: [0, 0, 1, 1], to: [0, 0, 0.5, 1], kind: 'push_in' },
        landscape,
        16 / 9,
      ),
    ).toBe(true);
  });

  it('is shown whole when the photo shape is not known', () => {
    expect(isWholePhoto(RECT_A as TimelineShot['motion'], landscape, null)).toBe(true);
  });
});

const motion = (from: number[], to: number[]) =>
  ({ from, to, kind: 'push_in' }) as TimelineShot['motion'];

describe('the transform that puts the rectangle over the frame', () => {
  it('is the identity for the full rectangle', () => {
    expect(cropTransform(motion([0, 0, 1, 1], [0, 0, 1, 1]), 0.5)).toBe(
      'translate(0%, 0%) scale(1, 1)',
    );
  });

  it('scales by the rectangle and moves its corner to the frame corner, at the end', () => {
    expect(cropTransform(motion([0, 0, 1, 1], [0.5, 0.5, 1, 1]), 1)).toBe(
      'translate(-100%, -100%) scale(2, 2)',
    );
  });

  it('is halfway between the two rectangles at half the progress', () => {
    // the rectangle [0.25, 0.25, 1, 1] is 0.75 wide: scale 1/0.75, corner at -0.25/0.75
    expect(cropTransform(motion([0, 0, 1, 1], [0.5, 0.5, 1, 1]), 0.5)).toBe(
      'translate(-33.33333%, -33.33333%) scale(1.33333, 1.33333)',
    );
  });

  it('follows a pan: the same size window sliding across the photo', () => {
    const pan = motion([0, 0, 0.5, 1], [0.5, 0, 1, 1]);
    expect(cropTransform(pan, 0)).toBe('translate(0%, 0%) scale(2, 1)');
    expect(cropTransform(pan, 1)).toBe('translate(-100%, 0%) scale(2, 1)');
  });
});

describe('a slide and a crossfade between two shots', () => {
  const two = (transition: string) =>
    doc([shot(0, 3, 2), shot(1, 5, 2, { transition, transition_s: 1 })], {
      title_card: null,
    });

  it('moves the shot before out to the left while the next comes in from the right', () => {
    const f = frameAt(two('slide'), 5.25);
    expect(f.layers).toHaveLength(2);
    expect(f.layers.map((l) => ('offset' in l ? l.offset : null))).toEqual([-25, 75]);
    expect(f.layers.map((l) => l.opacity)).toEqual([1, 1]);
  });

  it('is a crossfade under reduced motion, with nothing moved sideways', () => {
    const f = frameAt(two('slide'), 5.25, true);
    expect(f.layers.map((l) => ('offset' in l ? l.offset : null))).toEqual([0, 0]);
    expect(f.layers[1]!.opacity).toBeCloseTo(0.25);
  });

  it('keeps a crossfade a crossfade', () => {
    const f = frameAt(two('dissolve'), 5.5);
    expect(f.layers.map((l) => ('offset' in l ? l.offset : null))).toEqual([0, 0]);
    expect(f.layers[1]!.opacity).toBeCloseTo(0.5);
  });
});

describe('shots that share a frame', () => {
  const cells = (): TimelineShot[] => [
    shot(0, 3, 2, { split: { slot: 0, of: 2 } }),
    shot(1, 5, 2, { split: { slot: 1, of: 2 } }),
    shot(2, 7, 2),
  ];

  it('are one layer from the first cell start to the last cell end', () => {
    const d2 = doc(cells(), { end_card: null });
    for (const t of [3.5, 5.5, 6.9]) {
      const layers = frameAt(d2, t).layers;
      expect(layers).toHaveLength(1);
      expect(layers[0]).toMatchObject({ kind: 'split', indexes: [0, 1] });
    }
    expect(frameAt(d2, 7.5).layers[0]).toMatchObject({ kind: 'shot', index: 2 });
  });

  it('play their motion over the whole span of the frame', () => {
    const d2 = doc(cells(), { end_card: null });
    expect((frameAt(d2, 5).layers[0] as { progress: number }).progress).toBeCloseTo(0.5);
  });

  it('are crossfaded in whole from the shot before and out whole into the shot after', () => {
    const d3 = doc(
      [
        shot(0, 3, 2),
        shot(1, 5, 2, {
          split: { slot: 0, of: 2 },
          transition: 'dissolve',
          transition_s: 1,
        }),
        shot(2, 7, 2, { split: { slot: 1, of: 2 } }),
        shot(3, 9, 2, { transition: 'dissolve', transition_s: 1 }),
      ],
      { title_card: null, end_card: null },
    );
    const into = frameAt(d3, 5.5).layers;
    expect(into[0]).toMatchObject({ kind: 'shot', index: 0, progress: 1 });
    expect(into[1]).toMatchObject({ kind: 'split', indexes: [1, 2] });
    const out = frameAt(d3, 9.5).layers;
    expect(out[0]).toMatchObject({ kind: 'split', indexes: [1, 2], progress: 1 });
    expect(out[1]).toMatchObject({ kind: 'shot', index: 3 });
  });
});

describe('the chapter title card', () => {
  const chapter = doc(
    [shot(0, 3, 4, { chapter_title: 'Day 1', chapter_card_s: 1.5 }), shot(1, 7, 2)],
    { end_card: null },
  );

  it('fades in, stands, and fades out over the first shot of the chapter', () => {
    expect(frameAt(chapter, 3.0).chapterCard).toMatchObject({
      title: 'Day 1',
      opacity: 0,
    });
    expect(frameAt(chapter, 3.15).chapterCard!.opacity).toBeCloseTo(0.5);
    expect(frameAt(chapter, 3.75).chapterCard!.opacity).toBe(1);
    expect(frameAt(chapter, 4.35).chapterCard!.opacity).toBeCloseTo(0.5);
  });

  it('is gone after the served seconds and never on a shot that starts no chapter', () => {
    expect(frameAt(chapter, 4.6).chapterCard).toBeNull();
    expect(frameAt(chapter, 8).chapterCard).toBeNull();
  });
});
