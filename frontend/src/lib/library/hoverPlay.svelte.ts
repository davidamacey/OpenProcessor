/**
 * Hover play of a photo that has a clip (a live or motion photo): the clip plays, muted, once
 * the pointer has rested on the tile for a moment. Never on a touch screen (a finger has no
 * hover), and never when the person asked for less motion.
 */

/** How long the pointer rests on a tile before its clip starts. */
export const HOVER_DELAY_MS = 300;

export class HoverPlay {
  playing = $state(false);

  readonly #reducedMotion: () => boolean;
  #timer: ReturnType<typeof setTimeout> | undefined;

  /** `reducedMotion` says whether the person asked for less motion (read at each hover). */
  constructor(
    reducedMotion: () => boolean = () =>
      matchMedia('(prefers-reduced-motion: reduce)').matches,
  ) {
    this.#reducedMotion = reducedMotion;
  }

  enter(pointerType: string): void {
    this.leave();
    if (pointerType === 'touch' || this.#reducedMotion()) return;
    this.#timer = setTimeout(() => {
      this.playing = true;
    }, HOVER_DELAY_MS);
  }

  leave(): void {
    clearTimeout(this.#timer);
    this.#timer = undefined;
    this.playing = false;
  }
}
