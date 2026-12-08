import { afterEach, describe, expect, it } from 'vitest';
import {
  rememberOpened,
  rememberViewing,
  scrollTopForTile,
  takeAnchor,
  type OpenedPhoto,
} from '$lib/library/gridAnchor';

describe('the scroll position that brings a tile back in a plain list', () => {
  // A scroller 600 tall scrolled 1000 down; its top is at y=100 on the screen.
  const scroller = { scrollTop: 1000, top: 100, height: 600 };

  it('puts a tile where it stood when it was opened', () => {
    // the tile is now 50 below the scroller's top; it stood 120 below, so scroll 70 less
    expect(scrollTopForTile(scroller, { top: 150, height: 200 }, 120)).toBe(930);
  });

  it('puts a tile that was stepped to in the middle', () => {
    // 100 below the top now; centred it sits at (600 - 200) / 2 = 200, so scroll 100 less
    expect(scrollTopForTile(scroller, { top: 200, height: 200 }, null)).toBe(900);
  });

  it('never scrolls above the top', () => {
    expect(
      scrollTopForTile({ ...scroller, scrollTop: 10 }, { top: 100, height: 200 }, 500),
    ).toBe(0);
  });
});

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
