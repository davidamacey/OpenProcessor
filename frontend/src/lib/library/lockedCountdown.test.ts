import { describe, expect, it } from 'vitest';
import { LockedCountdown, secondsUntil } from './lockedCountdown.svelte';

describe('LockedCountdown', () => {
  it('counts down the served seconds on its own clock, not the wall clock', () => {
    let now = 1_000;
    const c = new LockedCountdown(() => now);
    c.set(900);
    expect(c.secondsLeft).toBe(900);
    expect(c.open).toBe(true);
    now += 61_000;
    c.tick();
    expect(c.secondsLeft).toBe(839);
  });

  it('is shut when the seconds run out and stays at zero', () => {
    let now = 0;
    const c = new LockedCountdown(() => now);
    c.set(2);
    now += 5_000;
    c.tick();
    expect(c.secondsLeft).toBe(0);
    expect(c.open).toBe(false);
    now += 5_000;
    c.tick();
    expect(c.secondsLeft).toBe(0);
  });

  it('a new served value replaces the count (each read of the folder extends it)', () => {
    let now = 0;
    const c = new LockedCountdown(() => now);
    c.set(60);
    now += 50_000;
    c.tick();
    expect(c.secondsLeft).toBe(10);
    c.set(900);
    now += 1_000;
    c.tick();
    expect(c.secondsLeft).toBe(899);
  });

  it('clear shuts it', () => {
    const c = new LockedCountdown(() => 0);
    c.set(30);
    c.clear();
    expect(c.open).toBe(false);
  });
});

describe('secondsUntil', () => {
  it('is the served instant minus now, never negative', () => {
    const now = Date.parse('2026-12-01T09:30:00Z');
    expect(secondsUntil('2026-12-01T09:40:00Z', now)).toBe(600);
    expect(secondsUntil('2026-12-01T09:00:00Z', now)).toBe(0);
  });

  it('is zero for no instant or one that is not a date', () => {
    expect(secondsUntil(null)).toBe(0);
    expect(secondsUntil('soon')).toBe(0);
  });
});
