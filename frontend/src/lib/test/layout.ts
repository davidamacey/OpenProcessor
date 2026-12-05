/**
 * Gives a jsdom test the layout a virtual list needs. jsdom lays nothing out, so a `VirtualList`
 * has no width and no viewport and draws no rows. `laidOut()` (call it once at the top of the test
 * file) makes every element 800 px wide and the scroller of a feed 600 px tall, and tells the
 * list so the way a browser's ResizeObserver would. `Element.scrollTo` is not in jsdom either: it
 * sets `scrollTop` and sends the scroll event.
 */
import { flushSync, tick } from 'svelte';
import { afterEach, beforeEach, vi } from 'vitest';

export const VIEWPORT = { width: 800, height: 600 };

export function laidOut(): void {
  beforeEach(() => {
    vi.stubGlobal(
      'ResizeObserver',
      class {
        constructor(private readonly callback: ResizeObserverCallback) {}
        observe(target: Element): void {
          // Only the element that holds a feed is the list's scroller; a size of its own is what
          // the virtualiser reads there.
          if (target.matches('[role="feed"]') || !target.querySelector('[role="feed"]'))
            return;
          queueMicrotask(() =>
            this.callback(
              [{ target, contentRect: VIEWPORT } as unknown as ResizeObserverEntry],
              this as unknown as ResizeObserver,
            ),
          );
        }
        unobserve(): void {}
        disconnect(): void {}
      },
    );
    vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockReturnValue(VIEWPORT.width);
    vi.spyOn(HTMLElement.prototype, 'clientHeight', 'get').mockReturnValue(
      VIEWPORT.height,
    );
    HTMLElement.prototype.scrollTo = function (
      this: HTMLElement,
      o?: ScrollToOptions | number,
    ) {
      if (typeof o === 'object' && o.top !== undefined) {
        this.scrollTop = o.top;
        this.dispatchEvent(new Event('scroll'));
      }
    } as typeof HTMLElement.prototype.scrollTo;
  });
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });
}

/** Lets the list read its width and viewport and draw its rows (a few microtask turns). */
export async function settle(): Promise<void> {
  for (let i = 0; i < 5; i++) {
    await tick();
    await Promise.resolve();
    flushSync();
  }
}
