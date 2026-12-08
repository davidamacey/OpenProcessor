import { describe, expect, it } from 'vitest';
import {
  resultCount,
  resultKind,
  resultPlural,
  showingWords,
} from '$lib/library/resultNoun';

const photo = { media_kind: 'photo' };
const video = { media_kind: 'video' };

describe('resultKind', () => {
  it('is photo for photos and for nothing loaded, video for videos, item for a mix', () => {
    expect(resultKind([])).toBe('photo');
    expect(resultKind([photo, photo])).toBe('photo');
    expect(resultKind([video, video])).toBe('video');
    expect(resultKind([photo, video])).toBe('item');
  });
});

describe('the words of a result list', () => {
  it('names the count, the list and the footer by what the tiles are', () => {
    expect(resultCount('video', '65', false)).toBe('65 videos');
    expect(resultCount('photo', '1', true)).toBe('1 photo');
    expect(resultCount('item', '2', false)).toBe('2 items');
    expect(showingWords('video')).toBe('videos');
    expect(showingWords('item')).toBe('photos and videos');
    expect(resultPlural('item')).toBe('items');
  });
});
