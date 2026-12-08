import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import FaceImage from '$lib/components/library/people/FaceImage.svelte';
import { mountUi } from '$lib/test/mountUi';

const URL_OF_FACE = '/curation/projects/p/library/faces/f1/thumbnail?c=0123456789ab';
const img = (host: HTMLElement) => host.querySelector('img');

describe('FaceImage', () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  it('asks for the served url as it is: its content key is the whole query', () => {
    const host = mountUi(FaceImage, { url: URL_OF_FACE });
    expect(new URL(img(host)!.src).search).toBe('?c=0123456789ab');
  });

  it('loads lazily by default and eagerly, with high priority, when it is on the first screen', () => {
    const lazy = img(mountUi(FaceImage, { url: URL_OF_FACE }))!;
    expect(lazy.getAttribute('loading')).toBe('lazy');
    expect(lazy.getAttribute('fetchpriority')).toBeNull();
    const eager = img(mountUi(FaceImage, { url: URL_OF_FACE, eager: true }))!;
    expect(eager.getAttribute('loading')).toBe('eager');
    expect(eager.getAttribute('fetchpriority')).toBe('high');
  });

  it('asks again after a failed load, and shows the picture when the second ask works', () => {
    const host = mountUi(FaceImage, { url: URL_OF_FACE });
    const first = img(host)!;
    first.dispatchEvent(new Event('error'));
    flushSync();
    vi.advanceTimersByTime(2_000);
    flushSync();
    const second = img(host)!;
    expect(second).not.toBe(first);
    expect(second.src).toBe(first.src);
    second.dispatchEvent(new Event('load'));
    flushSync();
    expect(second.classList.contains('opacity-100')).toBe(true);
  });

  it('gives up after a bounded number of asks and keeps the glyph', () => {
    const host = mountUi(FaceImage, { url: URL_OF_FACE });
    for (let i = 0; i < 10; i++) {
      img(host)!.dispatchEvent(new Event('error'));
      flushSync();
      vi.advanceTimersByTime(10_000);
      flushSync();
    }
    expect(img(host)!.classList.contains('opacity-0')).toBe(true);
    const before = img(host);
    vi.advanceTimersByTime(60_000);
    flushSync();
    expect(img(host)).toBe(before);
  });
});
