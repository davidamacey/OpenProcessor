import { describe, expect, it } from 'vitest';
import type { TimelineDocument, TimelineShot } from '$contracts/ts/libraryWire';
import { FIRST_TRACK_MIX, moveShot, withTrack } from './timelineEdits';

const shot = (i: number): TimelineShot => ({
  image_id: `p${i}`,
  start_s: 3 + i * 2,
  duration_s: 2 + i / 10,
  transition: i % 2 ? 'dissolve' : 'cut',
  transition_s: i % 2 ? 0.5 : 0,
  motion: { from: [0, 0, 1, 1], to: [0, 0, 1, i / 10 + 0.5], kind: 'pull_out' },
  chapter_title: i === 0 ? 'Arrival' : null,
  chapter_card_s: i === 0 ? 1.5 : null,
  caption: `c${i}`,
  split: null,
  clip: null,
});
const doc = (music: TimelineDocument['music'] = null): TimelineDocument => ({
  version: 1,
  preset: 'landscape_1080p',
  fps: 30,
  music,
  title_card: null,
  items: [shot(0), shot(1), shot(2), shot(3)],
  end_card: null,
});

describe('moving a photo', () => {
  it('shifts the photos between and leaves every slot its own time', () => {
    const moved = moveShot(doc(), 3, 1);
    expect(moved.items.map((s) => s.image_id)).toEqual(['p0', 'p3', 'p1', 'p2']);
    expect(moved.items.map((s) => s.start_s)).toEqual([3, 5, 7, 9]);
    expect(moved.items.map((s) => s.duration_s)).toEqual(
      doc().items.map((s) => s.duration_s),
    );
    expect(moved.items.map((s) => s.transition)).toEqual(
      doc().items.map((s) => s.transition),
    );
    expect(moved.items.map((s) => s.chapter_title)).toEqual([
      'Arrival',
      null,
      null,
      null,
    ]);
  });

  it('takes a photo its framing and caption along', () => {
    const moved = moveShot(doc(), 2, 0);
    expect(moved.items[0]).toMatchObject({
      image_id: 'p2',
      caption: 'c2',
      motion: shot(2).motion,
      start_s: 3,
    });
  });

  it('shows every photo alone after a move: a frame of cells was cropped for other photos', () => {
    const shared = doc();
    shared.items[1] = { ...shared.items[1]!, split: { slot: 0, of: 2 } };
    shared.items[2] = { ...shared.items[2]!, split: { slot: 1, of: 2 } };
    const moved = moveShot(shared, 3, 1);
    expect(moved.items.map((s) => s.split)).toEqual([null, null, null, null]);
    expect(moved.items.map((s) => s.chapter_card_s)).toEqual([1.5, null, null, null]);
  });

  it('changes nothing for a move to the same place or outside the list', () => {
    const d = doc();
    expect(moveShot(d, 1, 1)).toBe(d);
    expect(moveShot(d, 1, 9)).toBe(d);
    expect(moveShot(d, -1, 0)).toBe(d);
  });
});

describe('choosing a track', () => {
  it('keeps the mix of the track it replaces', () => {
    const mix = { track_id: 't1', start_s: 4, gain_db: -6, fade_in_s: 2, fade_out_s: 3 };
    expect(withTrack(doc(mix), 't2').music).toEqual({ ...mix, track_id: 't2' });
  });

  it('gives a first track the one served example mix, and no track none', () => {
    expect(withTrack(doc(), 't2').music).toEqual({ track_id: 't2', ...FIRST_TRACK_MIX });
    expect(withTrack(doc({ ...FIRST_TRACK_MIX, track_id: 't1' }), null).music).toBeNull();
  });
});
