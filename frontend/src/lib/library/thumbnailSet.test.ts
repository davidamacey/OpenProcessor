import { describe, expect, it } from 'vitest';
import { RENDITION_SIDES, pictureSet } from './thumbnailSet';

const ID = 'a'.repeat(32);
const SERVED = `/curation/projects/holiday/images/${ID}/thumbnail?c=9f3a1c04d2b7`;

describe('pictureSet', () => {
  it('offers the three stored renditions with their widths, the smallest as the src', () => {
    const set = pictureSet(SERVED, 1.5, 240);
    expect(set.src).toBe(SERVED);
    const entries = set.srcset!.split(', ');
    expect(entries).toHaveLength(RENDITION_SIDES.length);
    expect(entries.map((e) => e.split(' ')[1])).toEqual(['360w', '720w', '1600w']);
    expect(entries[0]).toBe(`${SERVED} 360w`);
  });

  it('keeps the content key on every entry and asks the route for the rendition by size', () => {
    const urls = pictureSet(SERVED, 1.5, 240)
      .srcset!.split(', ')
      .map((e) => new URL(e.split(' ')[0]!, 'http://x'));
    expect(urls.map((u) => u.searchParams.get('c'))).toEqual(
      Array(3).fill('9f3a1c04d2b7'),
    );
    expect(urls.map((u) => u.searchParams.get('size'))).toEqual([null, '720', '1600']);
  });

  it('says the width of a portrait photo, which is its short side, in each descriptor', () => {
    const entries = pictureSet(SERVED, 0.5, 120).srcset!.split(', ');
    expect(entries.map((e) => e.split(' ')[1])).toEqual(['180w', '360w', '800w']);
  });

  it('says how wide the tile is drawn in sizes, in whole pixels', () => {
    expect(pictureSet(SERVED, 1.5, 239.6).sizes).toBe('240px');
    expect(pictureSet(SERVED, 1.5, 0).sizes).toBe('1px');
  });

  it('treats an aspect it cannot use as square', () => {
    for (const aspect of [0, -1, Number.NaN]) {
      expect(pictureSet(SERVED, aspect, 100).srcset).toContain('360w');
      expect(pictureSet(SERVED, aspect, 100).srcset).toContain('1600w');
    }
  });

  it('leaves a face, a crop and a share picture a plain src', () => {
    for (const url of [
      `/curation/projects/holiday/library/faces/${ID}/thumbnail?c=abc`,
      `/curation/projects/holiday/crops/${ID}/thumbnail?v=1&c=abc`,
      `/s/tok/photos/${ID}/thumbnail?c=abc`,
    ]) {
      const set = pictureSet(url, 1.5, 100);
      expect(set).toEqual({ src: url });
    }
  });

  it('never asks for the original or a size above the largest stored one', () => {
    const entries = pictureSet(SERVED, 1.5, 4000).srcset!.split(', ');
    for (const e of entries) {
      expect(e).not.toMatch(/\/file|max_dim/);
      const size = new URL(e.split(' ')[0]!, 'http://x').searchParams.get('size');
      expect(size === null || Number(size) <= 1600).toBe(true);
    }
  });
});
