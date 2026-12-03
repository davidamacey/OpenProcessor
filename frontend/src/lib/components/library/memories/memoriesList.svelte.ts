/**
 * The memories list of one filter (state, kind, stage): the first page, then more by the served
 * cursor. A change of filter drops what was read and what is still on its way, so a slow answer for the old state can
 * never fill the new one.
 */
import type { MemoryCard, MemoryKindCount } from '$contracts/ts/libraryWire';
import { listMemories, type MemoriesFilter } from '$lib/api_libraryMemories';

export type ListStatus = 'loading' | 'ready' | 'failed';

export class MemoriesList {
  status = $state<ListStatus>('loading');
  error = $state<unknown>(null);
  cards = $state.raw<MemoryCard[]>([]);
  nextCursor = $state<string | null>(null);
  /** The served count of the memories in the list, with its two flags (capped, not finished). */
  total = $state(0);
  totalCapped = $state(false);
  totalUnknown = $state(false);
  /** A page after the first is on its way. */
  paging = $state(false);

  /** The kinds the list can be narrowed to, with their counts, as the first page served them. */
  kinds = $state.raw<MemoryKindCount[]>([]);

  #filter: MemoriesFilter = { state: null, kind: null, stage: null };
  #ctrl = new AbortController();

  /** Reads the first page of `filter`; the served order and counts are shown as they come. */
  async open(filter: MemoriesFilter): Promise<void> {
    this.#ctrl.abort();
    const mine = (this.#ctrl = new AbortController());
    this.#filter = filter;
    this.status = 'loading';
    this.cards = [];
    this.nextCursor = null;
    this.paging = false;
    try {
      const page = await listMemories({ ...filter, cursor: null }, mine.signal);
      if (mine.signal.aborted) return;
      this.cards = page.memories;
      this.kinds = page.kinds;
      this.total = page.total;
      this.totalCapped = page.total_capped;
      this.totalUnknown = page.total_unknown;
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
      const page = await listMemories({ ...this.#filter, cursor }, mine.signal);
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
