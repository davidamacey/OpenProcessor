import { describe, expect, it, vi } from 'vitest';
import type { CleanupCategory, LibraryFilter } from '$contracts/ts/libraryWire';
import { listOf, timelineHrefOf } from './categoryLink';

vi.mock('$lib/projectPaths', () => ({
  projectHref: (path: string) => `/p/holiday${path}`,
}));

const NONE: LibraryFilter = {
  taken_from: null,
  taken_to: null,
  on_this_day: null,
  class_name: null,
  place: null,
  geo_bbox: null,
  camera_model: null,
  lens_model: null,
  keyword: null,
  favourite: null,
  pick: null,
  album: null,
  not_in_album: null,
  has_location: null,
  text: null,
  smart_album: null,
  person: null,
  person_any: null,
  visibility: 'visible',
  collapse_stacks: null,
  quality: null,
  eyes: null,
  smiling: null,
  event: null,
  trip: null,
  folder: null,
  rule: null,
  size_min_bytes: null,
  size_max_bytes: null,
  colour: null,
  media_kind: null,
  plate_text: null,
  plate_text_match: null,
  plate_text_to_check: null,
};

const category = (over: Partial<CleanupCategory>): CleanupCategory => ({
  kind: 'blurry',
  title: 'Blurry photos',
  count: 1,
  count_capped: false,
  count_unknown: false,
  bytes: 1,
  bytes_freed: 1,
  bytes_moved: 0,
  sentence: 's',
  filter: null,
  ...over,
});

describe('where a clean-up list opens', () => {
  it('carries the terms of the served filter into the timeline address', () => {
    expect(timelineHrefOf({ ...NONE, quality: 'low' })).toBe(
      '/p/holiday/library?quality=low',
    );
    expect(
      timelineHrefOf({ ...NONE, class_name: ['screenshot'], collapse_stacks: false }),
    ).toBe('/p/holiday/library?class=screenshot&collapse_stacks=false');
  });

  it('opens a category with a filter in the timeline', () => {
    expect(listOf(category({ filter: { ...NONE, quality: 'low' } }))).toEqual({
      kind: 'timeline',
      href: '/p/holiday/library?quality=low',
    });
  });

  it('gives the repeated files their own list and the large videos the videos page', () => {
    expect(listOf(category({ kind: 'duplicate_files' }))).toEqual({ kind: 'files' });
    expect(listOf(category({ kind: 'large_videos' }))).toEqual({
      kind: 'videos',
      href: '/p/holiday/library/videos',
    });
  });
});
