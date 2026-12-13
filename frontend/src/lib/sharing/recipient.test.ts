import { describe, expect, it } from 'vitest';
import {
  groupByMonth,
  groupByOwner,
  moveStep,
  photoLabel,
  sentenceCase,
} from './recipient';

describe('groupByOwner', () => {
  it('keeps the served order of albums inside an owner and of the owners', () => {
    const albums = [
      { owner_name: 'Sam', title: 'a' },
      { owner_name: 'Alex', title: 'b' },
      { owner_name: 'Sam', title: 'c' },
    ];
    expect(
      groupByOwner(albums).map((g) => [g.owner, g.albums.map((a) => a.title)]),
    ).toEqual([
      ['Sam', ['a', 'c']],
      ['Alex', ['b']],
    ]);
  });
});

describe('groupByMonth', () => {
  it('makes one group per month in the order months first appear, undated photos last', () => {
    const photos = [
      { id: 1, taken: '2019-06-02T10:15:00' },
      { id: 2, taken: '2019-06-30T23:00:00' },
      { id: 3, taken: '2019-05-01T00:00:00' },
      { id: 4, taken: null },
      { id: 5, taken: '2019-06-01T00:00:00' },
    ];
    expect(groupByMonth(photos).map((g) => [g.key, g.photos.map((p) => p.id)])).toEqual([
      ['2019-06', [1, 2, 5]],
      ['2019-05', [3]],
      [null, [4]],
    ]);
  });
});

describe('moveStep', () => {
  const ids = ['a', 'b', 'c', 'd'];
  it('moves one earlier by placing the photo after the one two before it', () => {
    expect(moveStep(ids, 2, -1)).toEqual({ image_ids: ['c'], after_image_id: 'a' });
    expect(moveStep(ids, 1, -1)).toEqual({ image_ids: ['b'], after_image_id: null });
  });
  it('moves one later by placing the photo after the next one', () => {
    expect(moveStep(ids, 1, 1)).toEqual({ image_ids: ['b'], after_image_id: 'c' });
  });
  it('has nowhere to go past either end', () => {
    expect(moveStep(ids, 0, -1)).toBeNull();
    expect(moveStep(ids, 3, 1)).toBeNull();
  });
});

describe('words of a photo', () => {
  it('names the day and who added it', () => {
    const label = photoLabel({
      taken: '2019-06-02T10:15:00',
      added_by: { kind: 'guest', name: 'Gran' },
      media_kind: 'photo',
    });
    expect(label).toMatch(/^Photo of .*2019, added by Gran$/);
    expect(photoLabel({ taken: null, added_by: null, media_kind: 'photo' })).toBe(
      'Photo',
    );
    expect(photoLabel({ taken: null, added_by: null, media_kind: 'video' })).toBe(
      'Video',
    );
  });
  it('writes a served role word as a sentence-case label', () => {
    expect(sentenceCase('contributor')).toBe('Contributor');
  });
});
