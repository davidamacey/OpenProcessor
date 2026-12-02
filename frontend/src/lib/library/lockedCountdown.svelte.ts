/**
 * How long the locked folder stays open. The server is the only clock: an unlock answers the
 * seconds left, and every read of the folder answers the instant it is open until. The count
 * runs on the browser's monotonic clock from the served seconds, so a wrong wall clock cannot
 * shut the folder early or leave it open; the one place a timestamp becomes seconds is
 * `secondsUntil`, once per served instant.
 */
export function secondsUntil(instant: string | null, now: number = Date.now()): number {
  if (!instant) return 0;
  const at = Date.parse(instant);
  return Number.isNaN(at) ? 0 : Math.max(0, Math.round((at - now) / 1000));
}

export class LockedCountdown {
  /** Whole seconds left; 0 when the folder is shut or the time is up. */
  secondsLeft = $state(0);
  #deadline = 0;
  readonly #now: () => number;

  constructor(now: () => number = () => performance.now()) {
    this.#now = now;
  }

  /** The server said how long: start counting from it. */
  set(seconds: number): void {
    this.secondsLeft = Math.max(0, Math.round(seconds));
    this.#deadline = this.#now() + this.secondsLeft * 1000;
  }

  clear(): void {
    this.set(0);
  }

  get open(): boolean {
    return this.secondsLeft > 0;
  }

  /** One step of the count; the caller's timer calls it every second. */
  tick(): void {
    if (this.secondsLeft === 0) return;
    this.secondsLeft = Math.max(0, Math.ceil((this.#deadline - this.#now()) / 1000));
  }
}
