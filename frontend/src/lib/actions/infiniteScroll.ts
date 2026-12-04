/**
 * Svelte action: fires `onload` when the sentinel element comes within about one screen of the
 * visible area, so the next served page is in before the person reaches the end of the list.
 *
 * Usage:
 *   <div use:infiniteScroll={{ onload: more, disabled: !hasMore || loading || failed }}></div>
 *
 * Place the sentinel after the list's rows. The owner keeps the list's state; the action keeps
 * three promises about the calls:
 *
 * - one load at a time (a report that arrives while `onload` is running is dropped);
 * - after a load it asks the browser for a fresh report of the sentinel (`unobserve` then
 *   `observe`), taken after the new rows are laid out, so a short page keeps loading until the
 *   sentinel is out of the margin and a long one stops at once, with no timer and no guess;
 * - after a load that rejects it waits: the owner shows the served error with a Retry and sets
 *   `disabled`; the loading resumes when `disabled` turns false again.
 *
 * `disabled` is how the end of the list, a load under way and a shown error say "not now".
 * `rootMargin` is a vertical margin; the default `100% 0px` is one screen height of the scroll
 * root (https://developer.mozilla.org/docs/Web/API/IntersectionObserver/rootMargin).
 *
 * The root is the nearest scrolling ancestor (overflow auto or scroll), else the viewport: most
 * pages scroll inside a flex child, and a viewport-rooted observer never fires inside one.
 *
 * The list's own markup follows the WAI-ARIA feed pattern, see `InfiniteFooter.svelte`
 * (https://www.w3.org/WAI/ARIA/apg/patterns/feed/).
 */

import type { Action } from 'svelte/action';

export interface InfiniteScrollOptions {
  /** Callback fired when the sentinel enters the viewport. */
  onload: () => void | Promise<void>;
  /** Skip firing while true (e.g. while a fetch is in flight, or no more pages). */
  disabled?: boolean;
  /** Pre-fetch margin; the default `100% 0px` loads a screen ahead of the end. */
  rootMargin?: string;
}

function findScrollRoot(node: HTMLElement): HTMLElement | null {
  let cur: HTMLElement | null = node.parentElement;
  while (cur && cur !== document.body) {
    const style = getComputedStyle(cur);
    const oy = style.overflowY;
    const ox = style.overflowX;
    if (oy === 'auto' || oy === 'scroll' || ox === 'auto' || ox === 'scroll') {
      return cur;
    }
    cur = cur.parentElement;
  }
  return null;
}

const DEFAULT_MARGIN = '100% 0px';

export const infiniteScroll: Action<HTMLElement, InfiniteScrollOptions> = (
  node,
  initial,
) => {
  let opts = initial;
  let observer: IntersectionObserver | null = null;
  let firing = false;
  // A load rejected: wait for the owner to re-enable the sentinel rather than retry in a loop.
  let halted = false;
  let intersecting = false;

  /** Asks the browser for the sentinel's state as it is laid out now. */
  function refresh(): void {
    if (!observer) return;
    observer.unobserve(node);
    observer.observe(node);
  }

  async function maybeFire(): Promise<void> {
    if (!intersecting || opts.disabled || firing || halted) return;
    firing = true;
    try {
      await opts.onload();
    } catch {
      // The owner holds the error (it is shown with a Retry); the sentinel waits for `disabled`.
      halted = true;
    } finally {
      firing = false;
    }
    if (!halted) refresh();
  }

  function setup(): void {
    teardown();
    observer = new IntersectionObserver(
      (entries) => {
        intersecting = entries.some((e) => e.isIntersecting);
        void maybeFire();
      },
      { root: findScrollRoot(node), rootMargin: opts.rootMargin ?? DEFAULT_MARGIN },
    );
    observer.observe(node);
  }

  function teardown(): void {
    observer?.disconnect();
    observer = null;
  }

  setup();

  return {
    update(next: InfiniteScrollOptions): void {
      const marginChanged =
        (opts.rootMargin ?? DEFAULT_MARGIN) !== (next.rootMargin ?? DEFAULT_MARGIN);
      const reenabled = !!opts.disabled && !next.disabled;
      opts = next;
      if (marginChanged) {
        setup();
        return;
      }
      if (reenabled) {
        halted = false;
        refresh();
      }
    },
    destroy: teardown,
  };
};
