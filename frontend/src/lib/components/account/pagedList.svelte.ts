/**
 * One paged read of an account or admin list (passkeys, sessions, keys, activity, people, the
 * audit log): the rows so far, the first page itself (it may carry served options beside the
 * rows), the served cursor, and the state a view shows (loading, failed with its error, ready).
 * `rowsOf` says which field of a page holds its rows. A newer load drops the answer of an older
 * one.
 */
export interface PageShape {
  next_cursor: string | null;
}

export class PagedList<T, P extends PageShape> {
  items = $state<T[]>([]);
  first = $state<P | null>(null);
  status = $state<'loading' | 'ready' | 'failed'>('loading');
  error = $state<unknown>(null);
  next = $state<string | null>(null);
  loadingMore = $state(false);
  /** The last next page failed; the rows read so far stay and the foot offers a retry. */
  moreError = $state<unknown>(null);
  private controller: AbortController | null = null;
  private readonly fetchPage: (cursor: string | null, signal: AbortSignal) => Promise<P>;
  private readonly rowsOf: (page: P) => T[];

  constructor(
    fetchPage: (cursor: string | null, signal: AbortSignal) => Promise<P>,
    rowsOf: (page: P) => T[],
  ) {
    this.fetchPage = fetchPage;
    this.rowsOf = rowsOf;
  }

  async load(): Promise<void> {
    this.controller?.abort();
    const controller = new AbortController();
    this.controller = controller;
    this.status = 'loading';
    this.error = null;
    this.moreError = null;
    try {
      const page = await this.fetchPage(null, controller.signal);
      if (controller.signal.aborted) return;
      this.first = page;
      this.items = this.rowsOf(page);
      this.next = page.next_cursor;
      this.status = 'ready';
    } catch (e) {
      if (controller.signal.aborted) return;
      this.error = e;
      this.status = 'failed';
    }
  }

  async more(): Promise<void> {
    if (!this.next || this.loadingMore) return;
    const controller = this.controller;
    if (!controller) return;
    this.loadingMore = true;
    this.moreError = null;
    try {
      const page = await this.fetchPage(this.next, controller.signal);
      if (controller.signal.aborted) return;
      this.items = [...this.items, ...this.rowsOf(page)];
      this.next = page.next_cursor;
    } catch (e) {
      if (controller.signal.aborted) return;
      this.moreError = e;
    } finally {
      this.loadingMore = false;
    }
  }

  dispose(): void {
    this.controller?.abort();
  }
}
