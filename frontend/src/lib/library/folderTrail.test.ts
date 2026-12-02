import { describe, expect, it } from 'vitest';
import {
  folderCountText,
  folderPhotosHref,
  foldersHref,
  trailOfPath,
} from '$lib/library/folderTrail';

const node = { count: 1240, count_capped: false, count_unknown: false };

describe('the folder trail', () => {
  it('has a step for every part of a path, each opening its own level', () => {
    expect(trailOfPath('source/nas/Trips')).toEqual([
      { name: 'source', path: 'source' },
      { name: 'nas', path: 'source/nas' },
      { name: 'Trips', path: 'source/nas/Trips' },
    ]);
  });

  it('has no step for the top level', () => {
    expect(trailOfPath('')).toEqual([]);
  });

  it('ignores doubled and trailing slashes', () => {
    expect(trailOfPath('a//b/')).toEqual([
      { name: 'a', path: 'a' },
      { name: 'b', path: 'a/b' },
    ]);
  });
});

describe('folder addresses', () => {
  it('opens a level in the folders screen, with the path in the address', () => {
    expect(foldersHref('', 'holiday')).toBe('/p/holiday/library/folders');
    expect(foldersHref('source/nas/My trips', 'holiday')).toBe(
      '/p/holiday/library/folders?path=source%2Fnas%2FMy+trips',
    );
  });

  it('opens the photos of a folder as the timeline narrowed by it', () => {
    expect(folderPhotosHref('source/nas/2019', 'holiday')).toBe(
      '/p/holiday/library?folder=source%2Fnas%2F2019',
    );
  });
});

describe('the count of a folder', () => {
  it('reads as a number of photos, "+" when the count stopped at the cap', () => {
    expect(folderCountText(node)).toBe('1,240 photos');
    expect(folderCountText({ ...node, count: 1 })).toBe('1 photo');
    expect(folderCountText({ ...node, count: 10000, count_capped: true })).toBe(
      '10,000+ photos',
    );
  });

  it('never reads 0 for a count that timed out', () => {
    expect(folderCountText({ ...node, count: 0, count_unknown: true })).toBe('— photos');
  });
});
