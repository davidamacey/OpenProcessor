import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  DUCK_ATTACK_MS,
  DUCK_GAIN,
  DUCK_RELEASE_MS,
  END_FADE_MS,
  MusicDuck,
  duckStep,
} from './musicDuck';

describe('one ramp step', () => {
  it('goes down in the attack time and up in the release time', () => {
    expect(duckStep(1, DUCK_GAIN, DUCK_ATTACK_MS, 1)).toBeCloseTo(DUCK_GAIN);
    expect(duckStep(1, DUCK_GAIN, DUCK_ATTACK_MS / 2, 1)).toBeCloseTo(
      (1 + DUCK_GAIN) / 2,
    );
    expect(duckStep(DUCK_GAIN, 1, DUCK_RELEASE_MS, 1)).toBeCloseTo(1);
    expect(duckStep(DUCK_GAIN, 1, DUCK_RELEASE_MS / 2, 1)).toBeCloseTo(
      (1 + DUCK_GAIN) / 2,
    );
  });

  it('never passes the target', () => {
    expect(duckStep(1, DUCK_GAIN, 10_000, 1)).toBe(DUCK_GAIN);
    expect(duckStep(DUCK_GAIN, 1, 10_000, 1)).toBe(1);
    expect(duckStep(0.5, 0.5, 100, 1)).toBe(0.5);
  });
});

describe('the music volume under a clip', () => {
  beforeEach(() => {
    vi.useFakeTimers({
      toFake: ['requestAnimationFrame', 'cancelAnimationFrame', 'performance'],
    });
  });
  afterEach(() => vi.useRealTimers());

  it('starts at its own volume, ducks while a clip with sound plays and comes back', () => {
    const seen: number[] = [];
    const duck = new MusicDuck((v) => seen.push(v));
    duck.set(false, 0.5);
    expect(seen).toEqual([0.5]);
    duck.set(true, 0.5);
    vi.advanceTimersByTime(DUCK_ATTACK_MS + 40);
    expect(seen.at(-1)).toBeCloseTo(0.5 * DUCK_GAIN);
    duck.set(false, 0.5);
    vi.advanceTimersByTime(DUCK_RELEASE_MS + 40);
    expect(seen.at(-1)).toBeCloseTo(0.5);
    duck.dispose();
  });

  it('fades to silence at the end, calls done once, and a later set ramps up from there', () => {
    const seen: number[] = [];
    const done = vi.fn();
    const duck = new MusicDuck((v) => seen.push(v));
    duck.set(false, 0.5);
    duck.fadeOut(0.5, done);
    vi.advanceTimersByTime(END_FADE_MS / 2);
    expect(seen.at(-1)).toBeCloseTo(0.25, 1);
    expect(done).not.toHaveBeenCalled();
    vi.advanceTimersByTime(END_FADE_MS);
    expect(seen.at(-1)).toBe(0);
    expect(done).toHaveBeenCalledOnce();
    duck.set(false, 0.5);
    vi.advanceTimersByTime(DUCK_RELEASE_MS * 2);
    expect(seen.at(-1)).toBeCloseTo(0.5);
    duck.dispose();
  });

  it('a set during the fade cancels it, so done never runs', () => {
    const done = vi.fn();
    const duck = new MusicDuck(() => undefined);
    duck.set(false, 0.5);
    duck.fadeOut(0.5, done);
    vi.advanceTimersByTime(END_FADE_MS / 4);
    duck.set(false, 0.5);
    vi.advanceTimersByTime(END_FADE_MS * 2);
    expect(done).not.toHaveBeenCalled();
    duck.dispose();
  });
});
