/**
 * The music under a clip's own sound. The render ducks the music with a side-chain compressor
 * (attack 50 ms, release 600 ms, ratio 10); the preview has no mixer, so it lowers the track's
 * volume to a fixed fraction with the same attack and release, as a straight ramp on animation
 * frames. (Volume of a media element is ignored by iOS Safari: the music is not ducked there.)
 */
export const DUCK_GAIN = 0.2;
export const DUCK_ATTACK_MS = 50;
export const DUCK_RELEASE_MS = 600;

/** One ramp step: `current` moves toward `target` over `dtMs`, taking `DUCK_ATTACK_MS` (down) or
 *  `DUCK_RELEASE_MS` (up) for the whole way from the full volume to the ducked one. */
export function duckStep(
  current: number,
  target: number,
  dtMs: number,
  base: number,
): number {
  if (current === target) return target;
  const swing = base * (1 - DUCK_GAIN);
  const down = target < current;
  const move = (swing * dtMs) / (down ? DUCK_ATTACK_MS : DUCK_RELEASE_MS);
  return down ? Math.max(target, current - move) : Math.min(target, current + move);
}

export class MusicDuck {
  readonly #apply: (volume: number) => void;
  #volume: number | null = null;
  #frame = 0;
  #last = 0;

  constructor(apply: (volume: number) => void) {
    this.#apply = apply;
  }

  /** Ramps to `base` (the track's own volume), or to the ducked fraction of it. The first call sets
   *  the volume at once. */
  set(ducked: boolean, base: number): void {
    cancelAnimationFrame(this.#frame);
    const target = ducked ? base * DUCK_GAIN : base;
    if (this.#volume === null) {
      this.#volume = target;
      this.#apply(target);
      return;
    }
    this.#last = performance.now();
    const tick = (now: number): void => {
      this.#volume = duckStep(this.#volume ?? target, target, now - this.#last, base);
      this.#last = now;
      this.#apply(this.#volume);
      if (this.#volume !== target) this.#frame = requestAnimationFrame(tick);
    };
    this.#frame = requestAnimationFrame(tick);
  }

  dispose(): void {
    cancelAnimationFrame(this.#frame);
  }
}
