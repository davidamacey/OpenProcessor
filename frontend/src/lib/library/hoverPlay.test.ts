import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { HOVER_DELAY_MS, HoverPlay } from '$lib/library/hoverPlay.svelte';

describe('HoverPlay', () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  it('starts after the pointer has rested for 300 ms, and stops when it leaves', () => {
    const play = new HoverPlay(() => false);
    play.enter('mouse');
    vi.advanceTimersByTime(HOVER_DELAY_MS - 1);
    expect(play.playing).toBe(false);
    vi.advanceTimersByTime(2);
    expect(play.playing).toBe(true);
    play.leave();
    expect(play.playing).toBe(false);
  });

  it('does not start when the pointer leaves before the delay', () => {
    const play = new HoverPlay(() => false);
    play.enter('mouse');
    vi.advanceTimersByTime(200);
    play.leave();
    vi.advanceTimersByTime(500);
    expect(play.playing).toBe(false);
  });

  it('never starts for a finger', () => {
    const play = new HoverPlay(() => false);
    play.enter('touch');
    vi.advanceTimersByTime(1000);
    expect(play.playing).toBe(false);
  });

  it('never starts when the person asked for less motion', () => {
    const play = new HoverPlay(() => true);
    play.enter('mouse');
    vi.advanceTimersByTime(1000);
    expect(play.playing).toBe(false);
  });

  it('takes a pen like a mouse', () => {
    const play = new HoverPlay(() => false);
    play.enter('pen');
    vi.advanceTimersByTime(HOVER_DELAY_MS + 1);
    expect(play.playing).toBe(true);
  });
});
