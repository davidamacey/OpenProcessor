/**
 * The type-ahead of the search box: after a pause in typing it asks the server what the words
 * could mean (a place, a keyword, an album, an object class, a camera) and keeps the answer of
 * the last words only. Same debounce and abort pattern as `searchBox.svelte.ts`; that one is
 * typed to the crop search, so the library has its own small store.
 */
import type { SearchSuggest, SuggestItem } from '$contracts/ts/libraryWire';
import { getSearchSuggest } from '$lib/api_libraryPlaces';

/** A pause this long in typing sends the words. */
const DEBOUNCE_MS = 200;

export type ReadSuggest = (q: string, signal: AbortSignal) => Promise<SearchSuggest>;

export class SuggestStore {
  items = $state<SuggestItem[]>([]);
  status = $state<'idle' | 'loading' | 'ready' | 'failed'>('idle');
  /** The item the arrow keys are on; -1 when none. */
  highlight = $state(-1);

  readonly #read: ReadSuggest;
  readonly #debounceMs: number;
  #timer: ReturnType<typeof setTimeout> | null = null;
  #ctrl: AbortController | null = null;

  constructor(read: ReadSuggest = getSearchSuggest, debounceMs = DEBOUNCE_MS) {
    this.#read = read;
    this.#debounceMs = debounceMs;
  }

  /** The words changed: ask after a pause, or clear at once when they are blank. */
  input(words: string): void {
    this.#cancel();
    const q = words.trim();
    if (!q) {
      this.#reset();
      return;
    }
    this.status = 'loading';
    this.#timer = setTimeout(() => void this.#ask(q), this.#debounceMs);
  }

  /** Moves the highlight by `step` items, wrapping round; from none it lands on an end. */
  move(step: 1 | -1): void {
    const n = this.items.length;
    if (n === 0) return;
    this.highlight =
      this.highlight < 0 ? (step === 1 ? 0 : n - 1) : (this.highlight + step + n) % n;
  }

  /** Hides the suggestions (a pick, Escape, leaving the box). */
  close(): void {
    this.#cancel();
    this.#reset();
  }

  async #ask(q: string): Promise<void> {
    const ctrl = (this.#ctrl = new AbortController());
    try {
      const got = await this.#read(q, ctrl.signal);
      if (ctrl.signal.aborted) return;
      this.items = got.items;
      this.highlight = -1;
      this.status = 'ready';
    } catch {
      if (ctrl.signal.aborted) return;
      this.items = [];
      this.status = 'failed';
    }
  }

  #cancel(): void {
    if (this.#timer !== null) clearTimeout(this.#timer);
    this.#timer = null;
    this.#ctrl?.abort();
    this.#ctrl = null;
  }

  #reset(): void {
    this.items = [];
    this.highlight = -1;
    this.status = 'idle';
  }
}
