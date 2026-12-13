/**
 * The focus overlay of the photo open in the viewer: whether it is drawn and the map the server served
 * for it. The map is read once, on the first time the overlay is turned on for a photo, and never again
 * while that photo stays open; a photo with no stored grid (404 `grid_absent`) says so and draws nothing.
 */
import type { FocusMap } from '$contracts/ts/libraryWire';
import { apiErrorText, structuredDetail } from '$lib/api_errors';
import { getPhotoFocus } from '$lib/api_libraryFocus';

const ABSENT = 'grid_absent';

export class FocusOverlayState {
  shown = $state(false);
  status = $state<'idle' | 'loading' | 'ready' | 'absent' | 'failed'>('idle');
  map = $state.raw<FocusMap | null>(null);
  /** The server's sentence for the last refusal or failure; null when there is none. */
  error = $state<string | null>(null);

  #abort: AbortController | null = null;
  readonly #get: typeof getPhotoFocus;

  constructor(get: typeof getPhotoFocus = getPhotoFocus) {
    this.#get = get;
  }

  /** The overlay is back to off with nothing read (a new photo opened). */
  reset(): void {
    this.#abort?.abort();
    this.#abort = null;
    this.shown = false;
    this.status = 'idle';
    this.map = null;
    this.error = null;
  }

  /** Turns the overlay on or off; the first time on reads the map of `imageId`. */
  async toggle(imageId: string): Promise<void> {
    if (this.shown) {
      this.shown = false;
      return;
    }
    this.shown = true;
    if (this.status === 'ready') return;
    this.#abort?.abort();
    const mine = (this.#abort = new AbortController());
    this.status = 'loading';
    this.error = null;
    try {
      this.map = await this.#get(imageId, mine.signal);
      this.status = 'ready';
    } catch (e) {
      if (mine.signal.aborted) return;
      this.error = apiErrorText(e);
      this.status = structuredDetail(e)?.error === ABSENT ? 'absent' : 'failed';
      this.shown = false;
    }
  }
}
