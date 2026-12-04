import { afterEach, describe, expect, it, vi } from 'vitest';
import { LivePlayback, KEY } from '$lib/library/livePlayback.svelte';

describe('LivePlayback', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    sessionStorage.clear();
  });

  it('is on until the person turns it off', () => {
    expect(new LivePlayback().on).toBe(true);
  });

  it('keeps the choice for the tab and reads it back', () => {
    const play = new LivePlayback();
    play.set(false);
    expect(play.on).toBe(false);
    expect(sessionStorage.getItem(KEY)).toBe('off');
    expect(new LivePlayback().on).toBe(false);
    play.set(true);
    expect(sessionStorage.getItem(KEY)).toBeNull();
    expect(new LivePlayback().on).toBe(true);
  });

  it('lets a gesture play only while it is on and less motion was not asked for', () => {
    vi.stubGlobal('matchMedia', () => ({ matches: false }));
    const play = new LivePlayback();
    expect(play.gestureMayPlay()).toBe(true);
    play.set(false);
    expect(play.gestureMayPlay()).toBe(false);
    play.set(true);
    vi.stubGlobal('matchMedia', () => ({ matches: true }));
    expect(play.gestureMayPlay()).toBe(false);
  });

  it('works when storage is not available', () => {
    vi.stubGlobal('sessionStorage', {
      getItem: () => {
        throw new Error('blocked');
      },
      setItem: () => {
        throw new Error('blocked');
      },
      removeItem: () => {
        throw new Error('blocked');
      },
    });
    const play = new LivePlayback();
    expect(play.on).toBe(true);
    play.set(false);
    expect(play.on).toBe(false);
  });
});
