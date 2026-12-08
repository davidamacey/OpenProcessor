import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { TimelinePlayer } from './timelinePlayer.svelte';

beforeEach(() => {
  vi.useFakeTimers({
    toFake: ['requestAnimationFrame', 'cancelAnimationFrame', 'performance'],
  });
});
afterEach(() => vi.useRealTimers());

describe('the playhead', () => {
  it('runs with the clock while playing and stops at the end', () => {
    const p = new TimelinePlayer(() => 2);
    p.play();
    vi.advanceTimersByTime(1000);
    expect(p.time).toBeGreaterThan(0.9);
    expect(p.time).toBeLessThan(1.1);
    expect(p.playing).toBe(true);
    vi.advanceTimersByTime(3000);
    expect(p.time).toBe(2);
    expect(p.playing).toBe(false);
  });

  it('holds still when paused and goes on from where it was', () => {
    const p = new TimelinePlayer(() => 10);
    p.play();
    vi.advanceTimersByTime(500);
    p.pause();
    const at = p.time;
    vi.advanceTimersByTime(2000);
    expect(p.time).toBe(at);
    p.play();
    vi.advanceTimersByTime(500);
    expect(p.time).toBeGreaterThan(at);
  });

  it('keeps a seek inside the length and starts over when played at the end', () => {
    const p = new TimelinePlayer(() => 4);
    p.seek(99);
    expect(p.time).toBe(4);
    p.seek(-3);
    expect(p.time).toBe(0);
    p.seek(4);
    p.play();
    expect(p.time).toBe(0);
    expect(p.playing).toBe(true);
    p.dispose();
    expect(p.playing).toBe(false);
  });

  it('does not play a slideshow with no length', () => {
    const p = new TimelinePlayer(() => 0);
    p.play();
    expect(p.playing).toBe(false);
  });
});
