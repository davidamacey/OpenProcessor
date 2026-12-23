import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { THUMB_RETRY_DELAYS_MS } from '$lib/thumbnailRetry';
import { retryThumb } from './retryThumb';

const LONGEST = Math.max(...THUMB_RETRY_DELAYS_MS) * 1.5;

function image(onfail?: () => void) {
  const img = document.createElement('img');
  img.setAttribute('src', '/a.jpg');
  const detach = retryThumb(onfail)(img);
  const asked = vi.spyOn(img, 'setAttribute');
  return { img, detach, asked, fail: () => img.dispatchEvent(new Event('error')) };
}

describe('retryThumb', () => {
  beforeEach(() => void vi.useFakeTimers());
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it('never asks before the wait and spreads the tiles of one grid', () => {
    const random = vi.spyOn(Math, 'random').mockReturnValue(0);
    const first = image();
    first.fail();
    random.mockReturnValue(0.5);
    const second = image();
    second.fail();
    vi.advanceTimersByTime(THUMB_RETRY_DELAYS_MS[0]! - 1);
    expect(first.asked).not.toHaveBeenCalled();
    vi.advanceTimersByTime(1);
    expect(first.asked).toHaveBeenCalledExactlyOnceWith('src', '/a.jpg');
    expect(second.asked).not.toHaveBeenCalled();
    vi.advanceTimersByTime(THUMB_RETRY_DELAYS_MS[0]! / 4);
    expect(second.asked).toHaveBeenCalledOnce();
  });

  it('says it failed once, after the last try', () => {
    const onfail = vi.fn();
    const { fail } = image(onfail);
    for (const _ of THUMB_RETRY_DELAYS_MS) {
      fail();
      expect(onfail).not.toHaveBeenCalled();
      vi.advanceTimersByTime(LONGEST);
    }
    fail();
    expect(onfail).toHaveBeenCalledOnce();
  });

  it('leaves a tile that now shows another picture alone, and starts its count afresh', () => {
    const onfail = vi.fn();
    const { img, asked, fail } = image(onfail);
    fail();
    img.setAttribute('src', '/b.jpg');
    asked.mockClear();
    vi.advanceTimersByTime(LONGEST);
    expect(asked).not.toHaveBeenCalled();
    for (const _ of THUMB_RETRY_DELAYS_MS) {
      fail();
      vi.advanceTimersByTime(LONGEST);
    }
    expect(onfail).not.toHaveBeenCalled();
    expect(asked).toHaveBeenLastCalledWith('src', '/b.jpg');
  });

  it('asks nothing once the tile is gone', () => {
    const { detach, asked, fail } = image();
    fail();
    detach();
    vi.advanceTimersByTime(LONGEST);
    expect(asked).not.toHaveBeenCalled();
  });
});
