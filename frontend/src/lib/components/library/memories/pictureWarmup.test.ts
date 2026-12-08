import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { warmPictures } from './pictureWarmup';

interface Fake {
  src: string;
  settle: () => void;
}

describe('warmPictures', () => {
  let made: Fake[];

  beforeEach(() => {
    made = [];
    class FakeImage {
      src = '';
      #resolve: () => void = () => undefined;
      constructor() {
        made.push(this as unknown as Fake);
      }
      decode(): Promise<void> {
        return new Promise((resolve) => (this.#resolve = resolve));
      }
      settle(): void {
        this.#resolve();
      }
    }
    vi.stubGlobal('Image', FakeImage);
  });
  afterEach(() => vi.unstubAllGlobals());

  it('loads the pictures in order, a few at a time, each once', async () => {
    const urls = ['/a', '/b', '/c', '/d', '/a'];
    warmPictures(urls, new AbortController().signal, 2);
    expect(made.map((m) => m.src)).toEqual(['/a', '/b']);
    made[0]!.settle();
    await vi.waitFor(() => expect(made.map((m) => m.src)).toEqual(['/a', '/b', '/c']));
    made[1]!.settle();
    await vi.waitFor(() =>
      expect(made.map((m) => m.src)).toEqual(['/a', '/b', '/c', '/d']),
    );
    made[2]!.settle();
    made[3]!.settle();
    await Promise.resolve();
    expect(made).toHaveLength(4);
  });

  it('stops asking for more when it is aborted, and lets go of the one in flight', async () => {
    const ctl = new AbortController();
    warmPictures(['/a', '/b', '/c'], ctl.signal, 1);
    ctl.abort();
    expect(made[0]!.src).toBe('');
    made[0]!.settle();
    await Promise.resolve();
    await Promise.resolve();
    expect(made).toHaveLength(1);
  });
});
