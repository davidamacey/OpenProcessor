import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { PictureWarmer, limitsFor, picturesAhead, whenIdle } from './warm';

class FakeImage {
  static made: FakeImage[] = [];
  fetchPriority = '';
  decoding = '';
  sizes = '';
  srcset = '';
  src = '';
  #settle: { ok: () => void; fail: () => void } = { ok: () => {}, fail: () => {} };
  constructor() {
    FakeImage.made.push(this);
  }
  decode(): Promise<void> {
    return new Promise(
      (ok, fail) => (this.#settle = { ok, fail: () => fail(new Error('x')) }),
    );
  }
  load(): void {
    this.#settle.ok();
  }
  fail(): void {
    this.#settle.fail();
  }
}

const pic = (n: number) => ({ src: `/p/${n}`, srcset: `/p/${n} 360w`, sizes: '200px' });

beforeEach(() => {
  FakeImage.made = [];
  vi.stubGlobal('Image', FakeImage);
  vi.stubGlobal('requestIdleCallback', (fn: () => void) => {
    queueMicrotask(fn);
    return 1;
  });
  vi.stubGlobal('cancelIdleCallback', () => {});
});
afterEach(() => vi.unstubAllGlobals());

const idle = () => new Promise((r) => setTimeout(r, 0));

describe('limitsFor', () => {
  it('warms nothing on Save-Data or 2G, a trickle on 3G and a screen ahead otherwise', () => {
    expect(limitsFor({ saveData: true }).inFlight).toBe(0);
    expect(limitsFor({ effectiveType: '2g' }).inFlight).toBe(0);
    expect(limitsFor({ effectiveType: 'slow-2g' }).inFlight).toBe(0);
    expect(limitsFor({ effectiveType: '3g' })).toEqual({ inFlight: 1, pictures: 8 });
    expect(limitsFor({ effectiveType: '4g' }).inFlight).toBeGreaterThan(1);
    expect(limitsFor(undefined).inFlight).toBeGreaterThan(1);
  });
});

describe('PictureWarmer', () => {
  it('loads at most the in-flight limit at once and the next one as each finishes', async () => {
    const warmer = new PictureWarmer(() => ({ inFlight: 2, pictures: 10 }));
    warmer.warm([pic(1), pic(2), pic(3), pic(4)]);
    await idle();
    expect(FakeImage.made).toHaveLength(2);
    expect(warmer.loading).toBe(2);
    FakeImage.made[0]!.load();
    await idle();
    expect(FakeImage.made).toHaveLength(3);
    FakeImage.made[1]!.fail();
    FakeImage.made[2]!.load();
    await idle();
    FakeImage.made[3]!.load();
    await idle();
    expect(warmer.loading).toBe(0);
    expect(FakeImage.made.map((i) => i.src)).toEqual(['/p/1', '/p/2', '/p/3', '/p/4']);
  });

  it('asks for the picture the way a tile does: srcset and sizes, low priority, decoded async', async () => {
    const warmer = new PictureWarmer(() => ({ inFlight: 1, pictures: 1 }));
    warmer.warm([pic(1)]);
    await idle();
    const img = FakeImage.made[0]!;
    expect(img.srcset).toBe('/p/1 360w');
    expect(img.sizes).toBe('200px');
    expect(img.fetchPriority).toBe('low');
    expect(img.decoding).toBe('async');
  });

  it('queues no more than a screen of pictures', async () => {
    const warmer = new PictureWarmer(() => ({ inFlight: 100, pictures: 3 }));
    warmer.warm(Array.from({ length: 20 }, (_, i) => pic(i)));
    await idle();
    expect(FakeImage.made).toHaveLength(3);
  });

  it('aborts what is loading and drops the queue when the list is scrolled on', async () => {
    const warmer = new PictureWarmer(() => ({ inFlight: 1, pictures: 5 }));
    warmer.warm([pic(1), pic(2)]);
    await idle();
    const first = FakeImage.made[0]!;
    warmer.cancel();
    expect(first.src).toBe('');
    expect(warmer.loading).toBe(0);
    first.load();
    await idle();
    expect(FakeImage.made).toHaveLength(1);
  });

  it('replaces the queue of an earlier screen with the new one', async () => {
    const warmer = new PictureWarmer(() => ({ inFlight: 1, pictures: 5 }));
    warmer.warm([pic(1)]);
    warmer.warm([pic(9)]);
    await idle();
    expect(FakeImage.made.map((i) => i.src)).toEqual(['/p/9']);
  });

  it('starts at once, and loads a picture once, when it is not to wait for idle time', () => {
    const warmer = new PictureWarmer(() => ({ inFlight: 2, pictures: 10 }), {
      idle: false,
    });
    warmer.warm([{ src: '/a' }, { src: '/b' }, { src: '/a' }, { src: '/c' }]);
    expect(FakeImage.made.map((i) => i.src)).toEqual(['/a', '/b']);
  });

  it('does nothing on Save-Data', async () => {
    const warmer = new PictureWarmer(() => limitsFor({ saveData: true }));
    warmer.warm([pic(1)]);
    await idle();
    expect(FakeImage.made).toHaveLength(0);
  });
});

describe('whenIdle', () => {
  it('uses a short timer where the browser has no idle callback', async () => {
    vi.unstubAllGlobals();
    vi.stubGlobal('requestIdleCallback', undefined);
    const run = vi.fn();
    whenIdle(run);
    await new Promise((r) => setTimeout(r, 120));
    expect(run).toHaveBeenCalledTimes(1);
  });

  it('can be cancelled', async () => {
    vi.unstubAllGlobals();
    vi.stubGlobal('requestIdleCallback', undefined);
    const run = vi.fn();
    whenIdle(run)();
    await new Promise((r) => setTimeout(r, 120));
    expect(run).not.toHaveBeenCalled();
  });
});

describe('picturesAhead', () => {
  const items = Array.from({ length: 100 }, (_, i) => i);
  const rows = Array.from({ length: 25 }, (_, r) => ({ start: r * 4, end: r * 4 + 4 }));
  const pictureOf = (n: number, _box?: { width: number }) =>
    n % 10 === 9 ? null : { src: `/p/${n}` };

  it('takes the next screen of rows after the last one shown, in order', () => {
    // rows 2 to 4 are on screen: three rows ahead are rows 5, 6 and 7
    const got = picturesAhead(rows, items, 2, 4, pictureOf).map((p) => p.src);
    expect(got).toEqual(
      [20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]
        .filter((n) => n % 10 !== 9)
        .map((n) => `/p/${n}`),
    );
  });

  it('is empty at the end of the list and leaves out an item with no picture', () => {
    expect(picturesAhead(rows, items, 20, 24, pictureOf)).toEqual([]);
    expect(picturesAhead(rows, items, 0, 0, () => null)).toEqual([]);
  });

  it('looks one row ahead for a screen of one row', () => {
    expect(picturesAhead(rows, items, 3, 3, pictureOf)).toHaveLength(3);
  });

  it('tells the picture how wide its tile is drawn when the row is laid out by its pack', () => {
    const boxed = [
      { start: 0, end: 2, boxes: [{ width: 120 }, { width: 80 }] },
      { start: 2, end: 4, boxes: [{ width: 50 }, { width: 60 }] },
    ];
    const seen: (number | undefined)[] = [];
    picturesAhead(boxed, items, 0, 0, (_n, box) => {
      seen.push(box?.width);
      return null;
    });
    expect(seen).toEqual([50, 60]);
  });
});
