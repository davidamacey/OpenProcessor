import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { infiniteScroll, type InfiniteScrollOptions } from './infiniteScroll';

/** An IntersectionObserver the test drives: `report` delivers one entry, as the browser does on
 *  a change and on every fresh `observe()`. */
class FakeObserver {
  static all: FakeObserver[] = [];
  observed = new Set<Element>();
  observeCalls = 0;
  disconnected = false;
  constructor(
    readonly callback: IntersectionObserverCallback,
    readonly options: IntersectionObserverInit,
  ) {
    FakeObserver.all.push(this);
  }
  observe(el: Element): void {
    this.observed.add(el);
    this.observeCalls++;
    // Like the browser, a fresh observation reports the current state; `visible` is it.
    queueMicrotask(() => this.report(FakeObserver.visible()));
  }
  unobserve(el: Element): void {
    this.observed.delete(el);
  }
  disconnect(): void {
    this.disconnected = true;
    this.observed.clear();
  }
  report(isIntersecting: boolean): void {
    if (this.disconnected || this.observed.size === 0) return;
    this.callback(
      [{ isIntersecting } as IntersectionObserverEntry],
      this as unknown as IntersectionObserver,
    );
  }
  /** Whether the sentinel is on screen now; a test makes it depend on how much was loaded. */
  static visible: () => boolean = () => false;
}

const settle = async (): Promise<void> => {
  for (let i = 0; i < 6; i++) await Promise.resolve();
};

function mountSentinel(opts: InfiniteScrollOptions) {
  const node = document.createElement('div');
  document.body.appendChild(node);
  const action = infiniteScroll(node, opts)!;
  return { node, action, observer: () => FakeObserver.all.at(-1)! };
}

beforeEach(() => {
  FakeObserver.all = [];
  FakeObserver.visible = () => false;
  vi.stubGlobal('IntersectionObserver', FakeObserver);
});
afterEach(() => {
  vi.unstubAllGlobals();
  document.body.innerHTML = '';
});

describe('infiniteScroll', () => {
  it('prefetches about one viewport before the end of the list', () => {
    const { observer } = mountSentinel({ onload: vi.fn() });
    expect(observer().options.rootMargin).toBe('100% 0px');
  });

  it('loads the next page when the sentinel nears the screen', async () => {
    const onload = vi.fn();
    const { observer } = mountSentinel({ onload });
    observer().report(true);
    await settle();
    expect(onload).toHaveBeenCalledOnce();
  });

  it('never starts a second load while one is in flight', async () => {
    let finish!: () => void;
    const onload = vi.fn(() => new Promise<void>((done) => (finish = done)));
    const { observer } = mountSentinel({ onload });
    observer().report(true);
    observer().report(true);
    observer().report(true);
    await settle();
    expect(onload).toHaveBeenCalledTimes(1);
    finish();
    await settle();
  });

  it('asks the browser for a fresh report after a load, so a short page keeps loading', async () => {
    const onload = vi.fn();
    const { observer } = mountSentinel({ onload });
    // Still on screen after the first two short pages, pushed out by the third.
    FakeObserver.visible = () => onload.mock.calls.length < 3;
    observer().report(true);
    await settle();
    expect(onload).toHaveBeenCalledTimes(3);
  });

  it('stops asking once the sentinel has left the screen after a load', async () => {
    const onload = vi.fn();
    const { observer } = mountSentinel({ onload });
    observer().report(true); // the new rows push it out of the margin (visible stays false)
    await settle();
    expect(onload).toHaveBeenCalledOnce();
  });

  it('does not load at the end of the list (disabled)', async () => {
    const onload = vi.fn();
    const { observer } = mountSentinel({ onload, disabled: true });
    observer().report(true);
    await settle();
    expect(onload).not.toHaveBeenCalled();
  });

  it('after a failed load waits instead of retrying in a loop, and resumes when re-enabled', async () => {
    const onload = vi.fn().mockRejectedValue(new Error('served failure'));
    const { observer, action } = mountSentinel({ onload });
    FakeObserver.visible = () => true;
    observer().report(true);
    await settle();
    expect(onload).toHaveBeenCalledOnce();
    // The owner shows the error and disables the sentinel; a Retry re-enables it.
    action.update!({ onload, disabled: true });
    await settle();
    expect(onload).toHaveBeenCalledOnce();
    onload.mockResolvedValue(undefined);
    FakeObserver.visible = () => onload.mock.calls.length < 2;
    action.update!({ onload, disabled: false });
    await settle();
    // Re-enabled while the sentinel was last seen on screen: it loads once.
    expect(onload).toHaveBeenCalledTimes(2);
  });

  it('picks up work when disabled turns false while the sentinel is in view', async () => {
    const onload = vi.fn();
    const { observer, action } = mountSentinel({ onload, disabled: true });
    FakeObserver.visible = () => onload.mock.calls.length < 1;
    observer().report(true);
    await settle();
    action.update!({ onload, disabled: false });
    await settle();
    expect(onload).toHaveBeenCalled();
  });

  it('disconnects on destroy', () => {
    const { observer, action } = mountSentinel({ onload: vi.fn() });
    action.destroy!();
    expect(observer().disconnected).toBe(true);
  });
});
