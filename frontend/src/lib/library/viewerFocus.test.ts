import { afterEach, describe, expect, it } from 'vitest';
import { focusTileWhenShown, rememberViewerOpener } from '$lib/library/viewerFocus';

function add(tag: string, testid: string, imageId: string): HTMLElement {
  const el = document.createElement(tag);
  el.dataset.testid = testid;
  el.dataset.imageId = imageId;
  el.tabIndex = 0;
  document.body.append(el);
  return el;
}

afterEach(() => {
  document.body.replaceChildren();
  rememberViewerOpener(null);
});

describe('viewer focus', () => {
  it('gives focus back to the kind of element that opened the photo, not any twin of it', () => {
    const link = add('a', 'photo-along', 'p1');
    const pin = add('button', 'track-pin', 'p1');
    pin.focus();
    rememberViewerOpener(document.activeElement);
    document.body.focus();
    focusTileWhenShown('p1');
    expect(document.activeElement).toBe(pin);
    expect(document.activeElement).not.toBe(link);
  });

  it('forgets the opener once focus went back, so the next opening starts fresh', () => {
    const tile = add('button', 'photo-tile', 'p1');
    const pin = add('button', 'track-pin', 'p1');
    rememberViewerOpener(pin);
    focusTileWhenShown('p1');
    expect(document.activeElement).toBe(pin);
    focusTileWhenShown('p1');
    expect(document.activeElement).toBe(tile);
  });

  it('with no remembered opener it focuses whatever carries the photo id', () => {
    const tile = add('button', 'photo-tile', 'p2');
    focusTileWhenShown('p2');
    expect(document.activeElement).toBe(tile);
  });
});
