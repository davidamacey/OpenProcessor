/**
 * Drives the sentinels of `infiniteScroll` in a jsdom test: stubs IntersectionObserver for the
 * file, and `enter()` reports every sentinel mounted as on screen, as a person scrolling to the
 * foot of the list would. Call `stubSentinels()` once at the top of the test file.
 */
import { afterEach, beforeEach, vi } from 'vitest';

interface Watcher {
  callback: IntersectionObserverCallback;
  el: Element | null;
  gone: boolean;
}

export function stubSentinels(): { enter: () => void } {
  let watchers: Watcher[] = [];
  beforeEach(() => {
    watchers = [];
    vi.stubGlobal(
      'IntersectionObserver',
      class {
        readonly #w: Watcher;
        constructor(callback: IntersectionObserverCallback) {
          this.#w = { callback, el: null, gone: false };
          watchers.push(this.#w);
        }
        observe(el: Element): void {
          this.#w.el = el;
        }
        unobserve(): void {
          this.#w.el = null;
        }
        disconnect(): void {
          this.#w.gone = true;
        }
      },
    );
  });
  afterEach(() => vi.unstubAllGlobals());
  return {
    enter(): void {
      for (const w of watchers) {
        if (w.gone || !w.el?.isConnected) continue;
        w.callback(
          [{ isIntersecting: true } as IntersectionObserverEntry],
          {} as IntersectionObserver,
        );
      }
    },
  };
}
