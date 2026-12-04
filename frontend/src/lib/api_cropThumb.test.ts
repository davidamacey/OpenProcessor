import { describe, expect, it } from 'vitest';
import { getThumbUrl } from './api_cropRead';
import { mapRawCrop, type RawCrop } from './api_cropMap';

const SERVED = '/curation/projects/p/crops/c1/thumbnail?v=3&c=abc123def456';

describe('getThumbUrl', () => {
  it('uses the served URL, keeps its c key and sets the size', () => {
    const url = new URL(getThumbUrl(SERVED, 192)!, 'http://x');
    expect(url.pathname).toBe('/curation/projects/p/crops/c1/thumbnail');
    expect(url.searchParams.get('c')).toBe('abc123def456');
    expect(url.searchParams.get('v')).toBe('3');
    expect(url.searchParams.get('size')).toBe('192');
  });

  it('defaults to 160 and replaces a size the served URL carries', () => {
    expect(
      new URL(getThumbUrl(`${SERVED}&size=64`)!, 'http://x').searchParams.getAll('size'),
    ).toEqual(['160']);
  });

  it('builds no URL from an id: an item with no served thumbnail has no picture', () => {
    expect(getThumbUrl(undefined, 96)).toBeUndefined();
  });
});

describe('mapRawCrop', () => {
  it('carries the served thumbnail_url onto the crop', () => {
    const raw = {
      crop_id: 'c1',
      bbox_norm: [0, 0, 1, 1],
      thumbnail_url: SERVED,
    } as RawCrop;
    expect(mapRawCrop(raw).thumbnail_url).toBe(SERVED);
  });
});
