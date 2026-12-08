import { afterEach, describe, expect, it, vi } from 'vitest';
import { restoreScroll } from './restoreScroll';

/** A scroller whose scrollTop the test controls: `room` is how far it can scroll now. */
function scroller(room: () => number) {
  const el = document.createElement('div');
  let top = 0;
  Object.defineProperty(el, 'scrollTop', {
    get: () => top,
    set: (v: number) => (top = Math.min(v, room())),
  });
  return el;
}

afterEach(() => vi.useRealTimers());

describe('restoreScroll', () => {
  it('scrolls to the kept position once the rows are on screen', () => {
    vi.useFakeTimers();
    const el = scroller(() => 1000);
    const action = restoreScroll(el, { top: 310, ready: false })!;
    vi.runAllTimers();
    expect(el.scrollTop).toBe(0);
    action.update!({ top: 310, ready: true });
    vi.runAllTimers();
    expect(el.scrollTop).toBe(310);
  });

  it('waits for the rows to make room, for a few frames', () => {
    vi.useFakeTimers();
    let room = 0;
    const el = scroller(() => room);
    restoreScroll(el, { top: 310, ready: true });
    vi.advanceTimersByTime(40);
    expect(el.scrollTop).toBe(0);
    room = 2000;
    vi.advanceTimersByTime(40);
    expect(el.scrollTop).toBe(310);
  });

  it('does not take the position back after the person has scrolled on', () => {
    vi.useFakeTimers();
    const el = scroller(() => 1000);
    const action = restoreScroll(el, { top: 310, ready: true })!;
    vi.runAllTimers();
    el.scrollTop = 700;
    action.update!({ top: 310, ready: true });
    vi.runAllTimers();
    expect(el.scrollTop).toBe(700);
  });

  it('does nothing without a kept position', () => {
    vi.useFakeTimers();
    const el = scroller(() => 1000);
    restoreScroll(el, { top: null, ready: true });
    vi.runAllTimers();
    expect(el.scrollTop).toBe(0);
  });
});
