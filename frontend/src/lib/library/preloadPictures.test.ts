// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest';
import { preloadPictures } from './preloadPictures';

afterEach(() => vi.unstubAllGlobals());

describe('preloadPictures', () => {
  it('starts one low-priority image request for each url', () => {
    const made: HTMLImageElement[] = [];
    class FakeImage {
      decoding = 'auto';
      src = '';
      attrs: Record<string, string> = {};
      setAttribute(name: string, value: string): void {
        this.attrs[name] = value;
      }
      constructor() {
        made.push(this as unknown as HTMLImageElement);
      }
    }
    vi.stubGlobal('Image', FakeImage);
    preloadPictures(['/a?c=1', '/b?c=2']);
    expect(made.map((i) => i.src)).toEqual(['/a?c=1', '/b?c=2']);
    expect(
      made.every((i) => (i as never as FakeImage).attrs.fetchpriority === 'low'),
    ).toBe(true);
    expect(made.every((i) => i.decoding === 'async')).toBe(true);
  });

  it('asks for nothing when there is nothing to load', () => {
    const Spy = vi.fn();
    vi.stubGlobal('Image', Spy);
    preloadPictures([]);
    expect(Spy).not.toHaveBeenCalled();
  });
});
