import { describe, expect, it } from 'vitest';
import { abortUnfinished } from './abortUnfinished';

function image(complete: boolean): HTMLImageElement {
  const img = document.createElement('img');
  img.setAttribute('src', '/a.jpg');
  img.setAttribute('srcset', '/a.jpg 360w');
  Object.defineProperty(img, 'complete', { value: complete });
  return img;
}

describe('abortUnfinished', () => {
  it('stops a picture that is still loading when its tile goes', () => {
    const img = image(false);
    abortUnfinished(img)();
    expect(img.hasAttribute('src')).toBe(false);
    expect(img.hasAttribute('srcset')).toBe(false);
  });

  it('leaves a picture that finished alone', () => {
    const img = image(true);
    abortUnfinished(img)();
    expect(img.getAttribute('src')).toBe('/a.jpg');
  });

  it('fires no error event when it stops one', () => {
    const img = image(false);
    let errors = 0;
    img.addEventListener('error', () => (errors += 1));
    abortUnfinished(img)();
    expect(errors).toBe(0);
  });
});
