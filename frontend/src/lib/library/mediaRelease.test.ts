import { describe, expect, it, vi } from 'vitest';
import { releaseMedia, releasesMedia } from './mediaRelease';

describe('releaseMedia', () => {
  it('pauses the element, drops its source and loads so the decoder and the connection are let go', () => {
    const el = document.createElement('video');
    el.setAttribute('src', '/clip.mp4');
    const pause = vi.spyOn(el, 'pause').mockImplementation(() => undefined);
    const load = vi.spyOn(el, 'load').mockImplementation(() => undefined);
    releaseMedia(el);
    expect(pause).toHaveBeenCalledOnce();
    expect(el.hasAttribute('src')).toBe(false);
    expect(load).toHaveBeenCalledOnce();
  });

  it('is the action that runs when the element leaves the page', () => {
    const el = document.createElement('audio');
    el.setAttribute('src', '/track');
    vi.spyOn(el, 'pause').mockImplementation(() => undefined);
    const load = vi.spyOn(el, 'load').mockImplementation(() => undefined);
    const action = releasesMedia(el);
    expect(el.hasAttribute('src')).toBe(true);
    action.destroy();
    expect(el.hasAttribute('src')).toBe(false);
    expect(load).toHaveBeenCalledOnce();
  });
});
