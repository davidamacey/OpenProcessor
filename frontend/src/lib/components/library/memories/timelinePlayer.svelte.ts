/**
 * The playhead of the slideshow preview: a clock that runs on animation frames while playing and
 * stops at the end. It knows the length it is given and nothing about shots, cuts or music.
 */
export class TimelinePlayer {
  /** Seconds from the first frame. */
  time = $state(0);
  playing = $state(false);

  readonly #length: () => number;
  #frame = 0;
  #last = 0;

  constructor(length: () => number) {
    this.#length = length;
  }

  play(): void {
    if (this.playing || this.#length() <= 0) return;
    if (this.time >= this.#length()) this.time = 0;
    this.playing = true;
    this.#last = performance.now();
    this.#frame = requestAnimationFrame(this.#tick);
  }

  pause(): void {
    this.playing = false;
    cancelAnimationFrame(this.#frame);
  }

  toggle(): void {
    if (this.playing) this.pause();
    else this.play();
  }

  /** Moves the playhead; playing goes on from there. */
  seek(seconds: number): void {
    this.time = Math.min(Math.max(0, seconds), this.#length());
    this.#last = performance.now();
  }

  /** Stops the clock (the screen is leaving). */
  dispose(): void {
    this.pause();
  }

  readonly #tick = (now: number): void => {
    if (!this.playing) return;
    const end = this.#length();
    this.time = Math.min(end, this.time + (now - this.#last) / 1000);
    this.#last = now;
    if (this.time >= end) {
      this.playing = false;
      return;
    }
    this.#frame = requestAnimationFrame(this.#tick);
  };
}
