import { describe, expect, it } from 'vitest';
import type { TimelineDocument, TimelineShot } from '$contracts/ts/libraryWire';
import { clipAt, clipTarget, clipVideoIds } from './clipPlayback';

const still = (image_id: string, start_s: number, duration_s: number): TimelineShot => ({
  image_id,
  start_s,
  duration_s,
  transition: 'cut',
  transition_s: 0,
  motion: { from: [0, 0, 1, 1], to: [0, 0, 1, 1], kind: 'still' },
  chapter_title: null,
  chapter_card_s: null,
  caption: null,
  split: null,
  clip: null,
});
const clipShot = (
  image_id: string,
  start_s: number,
  from: number,
  to: number,
  with_sound = true,
): TimelineShot => ({
  ...still(image_id, start_s, to - from),
  clip: { image_id, start_s: from, end_s: to, with_sound },
});
const doc = (items: TimelineShot[]): TimelineDocument => ({
  version: 1,
  preset: 'landscape_1080p',
  fps: 30,
  music: null,
  title_card: null,
  items,
  end_card: null,
});

const timeline = doc([still('p1', 0, 3), clipShot('v1', 3, 10, 14), still('p2', 7, 3)]);

describe('the clip shot on screen', () => {
  it('is none while a photo shows, and before the first shot', () => {
    expect(clipAt(timeline, 1)).toBeNull();
    expect(clipAt(timeline, 8)).toBeNull();
    expect(clipAt(doc([clipShot('v1', 2, 0, 2)]), 1)).toBeNull();
  });

  it('is the clip with the time into the video, from the span start', () => {
    expect(clipAt(timeline, 3)).toEqual({
      index: 1,
      imageId: 'v1',
      withSound: true,
      mediaTime: 10,
    });
    expect(clipAt(timeline, 5.5)?.mediaTime).toBeCloseTo(12.5);
  });

  it('ends with its span: the next moment is the next shot', () => {
    expect(clipAt(timeline, 6.99)?.index).toBe(1);
    expect(clipAt(timeline, 7)).toBeNull();
  });

  it('carries whether the shot keeps its sound', () => {
    expect(clipAt(doc([clipShot('v1', 0, 0, 2, false)]), 1)?.withSound).toBe(false);
  });

  it('names each video once', () => {
    const twice = doc([
      clipShot('v1', 0, 0, 2),
      still('p', 2, 1),
      clipShot('v1', 3, 5, 7),
    ]);
    expect(clipVideoIds(twice)).toEqual(['v1']);
    expect(clipVideoIds(doc([still('p', 0, 1)]))).toEqual([]);
  });
});

describe('clipTarget', () => {
  const both = { hls: '/v/hls/index.m3u8', file: '/v/file' };

  it('plays the prepared stream first, then the plain file after a failed stream', () => {
    expect(clipTarget(both, undefined)).toEqual({
      url: '/v/hls/index.m3u8',
      media: 'hls',
    });
    expect(clipTarget(both, 'hls')).toEqual({ url: '/v/file', media: 'video' });
  });

  it('plays the plain file when no stream is ready, and nothing after the file failed', () => {
    expect(clipTarget({ hls: null, file: '/v/file' }, undefined)).toEqual({
      url: '/v/file',
      media: 'video',
    });
    expect(clipTarget(both, 'file')).toBeNull();
    expect(clipTarget({ hls: '/v/hls/index.m3u8', file: null }, 'hls')).toBeNull();
    expect(clipTarget(undefined, undefined)).toBeNull();
  });
});
