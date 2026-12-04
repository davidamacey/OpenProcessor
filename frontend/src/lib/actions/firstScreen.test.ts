// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest';
import { firstScreen } from './firstScreen';

function image(top: number, bottom: number): HTMLImageElement {
  const img = document.createElement('img');
  img.setAttribute('loading', 'lazy');
  img.getBoundingClientRect = () => ({ top, bottom }) as DOMRect;
  return img;
}

afterEach(() => vi.unstubAllGlobals());

describe('firstScreen', () => {
  it('loads an image that is on the first screen at once and with high priority', () => {
    vi.stubGlobal('innerHeight', 900);
    const img = image(120, 340);
    firstScreen(img);
    expect(img.getAttribute('loading')).toBe('eager');
    expect(img.getAttribute('fetchpriority')).toBe('high');
  });

  it('leaves an image below the first screen lazy', () => {
    vi.stubGlobal('innerHeight', 900);
    const img = image(1200, 1420);
    firstScreen(img);
    expect(img.getAttribute('loading')).toBe('lazy');
    expect(img.hasAttribute('fetchpriority')).toBe(false);
  });

  it('leaves an image above the first screen (scrolled past) lazy', () => {
    vi.stubGlobal('innerHeight', 900);
    const img = image(-400, -180);
    firstScreen(img);
    expect(img.getAttribute('loading')).toBe('lazy');
  });
});
