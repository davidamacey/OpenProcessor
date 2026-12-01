/**
 * One paged read of an account list (passkeys, sessions, keys, activity): the rows so far, the
 * first page itself (it may carry served options beside the rows), the served cursor, and the
 * state a view shows (loading, failed with its error, ready). A newer load drops the answer of
 * an older one.
 */
export interface PageShape<T> {
  items: T[];
  next_cursor: string | null;
}

export class PagedList<T, P extends PageShape<T>> {
  items = $state<T[]>([]);
  first = $state<P | null>(null);
  status = $state<'loading' | 'ready' | 'failed'>('loading');
  error = $state<unknown>(null);
  next = $state<string | null>(null);
  loadingMore = $state(false);
  private controller: AbortController | null = null;
  private readonly fetchPage: (cursor: string | null, signal: AbortSignal) => Promise<P>;

  constructor(fetchPage: (cursor: string | null, signal: AbortSignal) => Promise<P>) {
    this.fetchPage = fetchPage;
  }

  async load(): Promise<void> {
    this.controller?.abort();
    const controller = new AbortController();
    this.controller = controller;
    this.status = 'loading';
    this.error = null;
    try {
      const page = await this.fetchPage(null, controller.signal);
      if (controller.signal.aborted) return;
      this.first = page;
      this.items = page.items;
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
    try {
      const page = await this.fetchPage(this.next, controller.signal);
      if (controller.signal.aborted) return;
      this.items = [...this.items, ...page.items];
      this.next = page.next_cursor;
    } catch (e) {
      if (controller.signal.aborted) return;
      this.error = e;
      this.status = 'failed';
    } finally {
      this.loadingMore = false;
    }
  }

  dispose(): void {
    this.controller?.abort();
  }
}
