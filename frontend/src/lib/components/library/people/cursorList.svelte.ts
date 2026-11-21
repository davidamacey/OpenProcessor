/**
 * A list read page by page in the served order, by cursor: the people of the People screen, the
 * faces of a person, the suggestions waiting for a yes or a no. The page reader is the caller's,
 * so one store serves every list. Nothing here sorts, filters or counts: the total is the
 * server's, and so is its cap.
 */
export interface Page<T> {
  items: T[];
  next_cursor: string | null;
  total: number;
  total_capped: boolean;
  total_unknown: boolean;
}

export type ReadPage<T> = (
  cursor: string | null,
  signal: AbortSignal,
) => Promise<Page<T>>;

export class CursorList<T> {
  status = $state<'loading' | 'ready' | 'failed'>('loading');
  error = $state<unknown>(null);
  items = $state.raw<T[]>([]);
  total = $state(0);
  totalCapped = $state(false);
  totalUnknown = $state(false);
  nextCursor = $state<string | null>(null);
  /** The next page is being read. */
  moreBusy = $state(false);
  moreError = $state<unknown>(null);

  readonly #read: ReadPage<T>;
  #ctrl = new AbortController();

  constructor(read: ReadPage<T>) {
    this.#read = read;
  }

  /** Reads the first page. `quiet` keeps the items on screen until the fresh page arrives
   *  (after a write), instead of showing the loading state. */
  async load(quiet = false): Promise<void> {
    this.#ctrl.abort();
    this.#ctrl = new AbortController();
    const signal = this.#ctrl.signal;
    if (!quiet) this.status = 'loading';
    this.error = null;
    this.moreError = null;
    try {
      const res = await this.#read(null, signal);
      this.items = res.items;
      this.total = res.total;
      this.totalCapped = res.total_capped;
      this.totalUnknown = res.total_unknown;
      this.nextCursor = res.next_cursor;
      this.status = 'ready';
    } catch (e) {
      if (signal.aborted) return;
      this.error = e;
      this.status = 'failed';
    }
  }

  /** Reads the next page and appends it. */
  async more(): Promise<void> {
    if (this.moreBusy || this.nextCursor === null) return;
    const signal = this.#ctrl.signal;
    this.moreBusy = true;
    this.moreError = null;
    try {
      const res = await this.#read(this.nextCursor, signal);
      this.items = [...this.items, ...res.items];
      this.nextCursor = res.next_cursor;
    } catch (e) {
      if (signal.aborted) return;
      this.moreError = e;
    } finally {
      this.moreBusy = false;
    }
  }

  dispose(): void {
    this.#ctrl.abort();
  }
}
