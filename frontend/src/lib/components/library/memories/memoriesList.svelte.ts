/**
 * The memories list of one state: the first page, then more by the served cursor. A change of
 * state drops what was read and what is still on its way, so a slow answer for the old state can
 * never fill the new one.
 */
import type { MemoryCard } from '$contracts/ts/libraryWire';
import { listMemories } from '$lib/api_libraryMemories';

export type ListStatus = 'loading' | 'ready' | 'failed';

export class MemoriesList {
  status = $state<ListStatus>('loading');
  error = $state<unknown>(null);
  cards = $state.raw<MemoryCard[]>([]);
  nextCursor = $state<string | null>(null);
  /** A page after the first is on its way. */
  paging = $state(false);

  #state: string | null = null;
  #ctrl = new AbortController();

  /** Reads the first page of `state`; the served order and counts are shown as they come. */
  async open(state: string | null): Promise<void> {
    this.#ctrl.abort();
    const mine = (this.#ctrl = new AbortController());
    this.#state = state;
    this.status = 'loading';
    this.cards = [];
    this.nextCursor = null;
    this.paging = false;
    try {
      const page = await listMemories({ state, cursor: null }, mine.signal);
      if (mine.signal.aborted) return;
      this.cards = page.memories;
      this.nextCursor = page.next_cursor;
      this.status = 'ready';
    } catch (e) {
      if (mine.signal.aborted) return;
      this.error = e;
      this.status = 'failed';
    }
  }

  /** Reads the next page and appends it. */
  async more(): Promise<void> {
    const cursor = this.nextCursor;
    if (cursor === null || this.paging) return;
    const mine = this.#ctrl;
    this.paging = true;
    try {
      const page = await listMemories({ state: this.#state, cursor }, mine.signal);
      if (mine.signal.aborted) return;
      this.cards = [...this.cards, ...page.memories];
      this.nextCursor = page.next_cursor;
    } catch (e) {
      if (mine.signal.aborted) return;
      this.error = e;
      this.status = 'failed';
    } finally {
      if (!mine.signal.aborted) this.paging = false;
    }
  }

  /** Stops what is on its way (the screen is leaving). */
  close(): void {
    this.#ctrl.abort();
  }
}
