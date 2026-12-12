/**
 * The video-time row of an item that is a still copied from a video: the served
 * `origin_t_s` as a clock, and no row for any other item.
 */
import { afterEach, describe, expect, it } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import type { Crop } from '$lib/types';
import VideoStillRows from './VideoStillRows.svelte';

let target: HTMLDListElement;
let instance: Record<string, unknown> | undefined;

function render(crop: Partial<Crop>) {
  target = document.createElement('dl');
  document.body.appendChild(target);
  instance = mount(VideoStillRows, { target, props: { crop: crop as Crop } });
  flushSync();
}

afterEach(() => {
  if (instance) unmount(instance);
  instance = undefined;
  target?.remove();
});

describe('VideoStillRows', () => {
  it('shows the video time of a still as served', () => {
    render({ origin_t_s: 75.4 });
    expect(
      target.querySelector('[data-testid="video-still-time"]')!.textContent,
    ).toContain('1:15');
    expect(target.textContent).toContain('Video time');
  });

  it('shows time zero (the first frame) and nothing for a photo', () => {
    render({ origin_t_s: 0 });
    expect(
      target.querySelector('[data-testid="video-still-time"]')!.textContent,
    ).toContain('0:00');
    unmount(instance!);
    target.remove();
    render({ origin_t_s: null });
    expect(target.querySelector('[data-testid="video-still-time"]')).toBeNull();
  });
});
