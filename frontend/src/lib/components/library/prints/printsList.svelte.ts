/**
 * The documents list: the first page, then more by the served cursor, with the kinds the
 * library can make (the empty state names them and each card reads its kind's label from
 * them). A reopen drops what was read and what is still on its way.
 */
import type { PrintCard, PrintKindInfo } from '$contracts/ts/libraryWire';
import { getPrintProfiles, listPrints } from '$lib/api_libraryPrints';

export type ListStatus = 'loading' | 'ready' | 'failed';

export class PrintsList {
  status = $state<ListStatus>('loading');
  error = $state<unknown>(null);
  cards = $state.raw<PrintCard[]>([]);
  kinds = $state.raw<PrintKindInfo[]>([]);
  nextCursor = $state<string | null>(null);
  /** A page after the first is on its way. */
  paging = $state(false);
  /** A page after the first failed; what was read stays on screen. */
  pagingError = $state<unknown>(null);

  #ctrl = new AbortController();

  async open(): Promise<void> {
    this.#ctrl.abort();
    const mine = (this.#ctrl = new AbortController());
    this.status = 'loading';
    this.cards = [];
    this.nextCursor = null;
    this.paging = false;
    this.pagingError = null;
    try {
      const [page, profiles] = await Promise.all([
        listPrints(null, mine.signal),
        getPrintProfiles(mine.signal),
      ]);
      if (mine.signal.aborted) return;
      this.cards = page.prints;
      this.nextCursor = page.next_cursor;
      this.kinds = profiles.kinds;
      this.status = 'ready';
    } catch (e) {
      if (mine.signal.aborted) return;
      this.error = e;
      this.status = 'failed';
    }
  }

  async more(): Promise<void> {
    const cursor = this.nextCursor;
    if (cursor === null || this.paging) return;
    const mine = this.#ctrl;
    this.paging = true;
    this.pagingError = null;
    try {
      const page = await listPrints(cursor, mine.signal);
      if (mine.signal.aborted) return;
      this.cards = [...this.cards, ...page.prints];
      this.nextCursor = page.next_cursor;
    } catch (e) {
      if (!mine.signal.aborted) this.pagingError = e;
    } finally {
      if (!mine.signal.aborted) this.paging = false;
    }
  }

  /** Takes a deleted document's card away. */
  remove(printId: string): void {
    this.cards = this.cards.filter((c) => c.print_id !== printId);
  }

  close(): void {
    this.#ctrl.abort();
  }
}
