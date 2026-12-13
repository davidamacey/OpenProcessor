/**
 * A picture with the served blur and cover drawn over it: the layer is placed in the picture's own
 * rectangle from the loaded size, the whole box is covered until that size is known, and a pending
 * picture is covered whole. A picture with nothing to draw is a plain picture.
 */
import { describe, expect, it } from 'vitest';
import { flushSync } from 'svelte';
import CoveredPicture from '$components/privacy/CoveredPicture.svelte';
import { mountUi } from '$lib/test/mountUi';

const FACE = { kind: 'face', style: 'blur', box: [0.2, 0.1, 0.4, 0.5] };

function loaded(el: HTMLElement, width: number, height: number): void {
  const img = el.querySelector('img')!;
  Object.defineProperty(img, 'naturalWidth', { value: width, configurable: true });
  Object.defineProperty(img, 'naturalHeight', { value: height, configurable: true });
  img.dispatchEvent(new Event('load'));
  flushSync();
}
const boxes = (el: HTMLElement) => el.querySelectorAll('[data-testid=redact-box]');
const placeholder = (el: HTMLElement) => el.querySelector('[data-testid=redact-pending]');

describe('CoveredPicture', () => {
  it('is a plain picture when nothing is to be drawn', () => {
    const el = mountUi(CoveredPicture, { src: '/t/1' });
    expect(el.querySelector('img')).not.toBeNull();
    expect(boxes(el)).toHaveLength(0);
    expect(placeholder(el)).toBeNull();
    expect(el.querySelector('[data-testid=redact-picture]')).toBeNull();
  });

  it('covers the whole box until the size of the picture is known, then draws the boxes in it', () => {
    const el = mountUi(CoveredPicture, { src: '/t/1', boxes: [FACE] });
    expect(placeholder(el)).not.toBeNull();
    expect(boxes(el)).toHaveLength(0);
    loaded(el, 1500, 1000);
    expect(placeholder(el)).toBeNull();
    expect(boxes(el)).toHaveLength(1);
    const frame = el.querySelector<HTMLElement>('[data-testid=redact-picture]')!;
    expect(frame.style.aspectRatio).toBe('1.5 / 1');
  });

  it('keeps a cropped picture and its boxes in step: the picture rectangle covers the box', () => {
    const el = mountUi(CoveredPicture, { src: '/t/1', boxes: [FACE], fit: 'cover' });
    loaded(el, 1000, 1500);
    const frame = el.querySelector<HTMLElement>('[data-testid=redact-picture]')!;
    expect(frame.style.width).toContain('max(');
    const letterboxed = mountUi(CoveredPicture, {
      src: '/t/1',
      boxes: [FACE],
      fit: 'contain',
    });
    loaded(letterboxed, 1000, 1500);
    expect(
      letterboxed.querySelector<HTMLElement>('[data-testid=redact-picture]')!.style.width,
    ).toContain('min(');
  });

  it('covers the whole box while the server says the boxes are not all there, even with a size', () => {
    const el = mountUi(CoveredPicture, { src: '/t/1', pending: true });
    loaded(el, 1500, 1000);
    expect(placeholder(el)).not.toBeNull();
    expect(boxes(el)).toHaveLength(0);
  });
});
