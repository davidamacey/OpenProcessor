import { afterEach, describe, expect, it } from 'vitest';
import {
  rememberOpened,
  rememberViewing,
  takeAnchor,
  type OpenedPhoto,
} from '$lib/library/gridAnchor';

const OPENED: OpenedPhoto = {
  listKey: '/p/holiday/library',
  imageId: 'p2019-00007',
  month: '2019-06',
  offset: 120,
};

afterEach(() => sessionStorage.clear());

describe('the anchor a grid returns to', () => {
  it('is the photo that was opened, in its month, at the place its tile stood', () => {
    rememberOpened(OPENED);
    expect(takeAnchor(OPENED.listKey)).toEqual({
      imageId: 'p2019-00007',
      month: '2019-06',
      offset: 120,
    });
  });

  it('follows the viewer: a photo stepped to is the anchor, its month asked of the server', () => {
    rememberOpened(OPENED);
    rememberViewing('p2019-00008');
    rememberViewing('p2019-00009');
    expect(takeAnchor(OPENED.listKey)).toEqual({
      imageId: 'p2019-00009',
      month: null,
      offset: null,
    });
  });

  it('is the opened photo again after the viewer steps back to it', () => {
    rememberOpened(OPENED);
    rememberViewing('p2019-00008');
    rememberViewing(OPENED.imageId);
    expect(takeAnchor(OPENED.listKey)?.offset).toBe(120);
  });

  it('is taken once: a later visit to the grid opens at the top', () => {
    rememberOpened(OPENED);
    expect(takeAnchor(OPENED.listKey)).not.toBeNull();
    expect(takeAnchor(OPENED.listKey)).toBeNull();
  });

  it('is for the list it was opened from, and another list drops it', () => {
    rememberOpened(OPENED);
    expect(takeAnchor('/p/holiday/library/albums/a1')).toBeNull();
    expect(takeAnchor(OPENED.listKey)).toBeNull();
  });

  it('is nothing when no photo was opened from a grid (a shared link)', () => {
    rememberViewing('p2019-00008');
    expect(takeAnchor(OPENED.listKey)).toBeNull();
  });

  it('is nothing when what is stored is unreadable', () => {
    sessionStorage.setItem('cropwright.gridAnchor', '{"opened":1}');
    expect(takeAnchor(OPENED.listKey)).toBeNull();
    sessionStorage.setItem('cropwright.gridAnchor', 'not json');
    expect(takeAnchor(OPENED.listKey)).toBeNull();
  });
});
