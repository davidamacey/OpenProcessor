/**
 * Svelte action for a list's scroller: once the list's rows are on screen (`ready`), scrolls to the
 * position a list kept (`createPager`'s `restoredScroll`), so Back and a re-opened screen return
 * to where the person was. It tries for a few frames because the rows that give the scroller its
 * height are laid out a frame after the data arrives, applies once, and never takes the position
 * back after the person has scrolled on.
 *
 *   <div bind:this={scroller} use:restoreScroll={{ top: pager.restoredScroll, ready: pager.loaded }}>
 */
import type { Action } from 'svelte/action';

export interface RestoreScrollOptions {
  /** The kept position; null when there is none. */
  top: number | null;
  /** The rows are in the page. */
  ready: boolean;
}

/** Frames to wait for the rows to make room before giving up. */
const FRAMES = 30;
const FRAME_MS = 16;

export const restoreScroll: Action<HTMLElement, RestoreScrollOptions> = (
  node,
  initial,
) => {
  let started = false;
  let timer: ReturnType<typeof setTimeout> | null = null;

  function attempt(top: number, frame: number): void {
    node.scrollTop = top;
    // The scroller clamps to what it can scroll now; short of the target, the rows are not tall yet.
    if (Math.abs(node.scrollTop - top) < 1 || frame >= FRAMES) return;
    timer = setTimeout(() => attempt(top, frame + 1), FRAME_MS);
  }

  function run(opts: RestoreScrollOptions): void {
    if (started || !opts.ready || opts.top === null || opts.top <= 0) return;
    started = true;
    attempt(opts.top, 0);
  }

  run(initial);
  return {
    update: run,
    destroy(): void {
      if (timer) clearTimeout(timer);
    },
  };
};
