/**
 * One read of a served answer with its loading, ready and failed states, shared by the sharing
 * screens (owner, recipient and link visitor). A write that answers with the fresh state hands it
 * to `set`; `load(true)` re-reads without going back to the loading state.
 */
export class ReadState<T> {
  status = $state<'loading' | 'ready' | 'failed'>('loading');
  data = $state.raw<T | null>(null);
  error = $state<unknown>(null);

  readonly #read: (signal: AbortSignal) => Promise<T>;
  #ctrl = new AbortController();

  constructor(read: (signal: AbortSignal) => Promise<T>) {
    this.#read = read;
  }

  async load(quiet = false): Promise<void> {
    this.#ctrl.abort();
    this.#ctrl = new AbortController();
    const signal = this.#ctrl.signal;
    if (!quiet) this.status = 'loading';
    this.error = null;
    try {
      const got = await this.#read(signal);
      if (signal.aborted) return;
      this.data = got;
      this.status = 'ready';
    } catch (e) {
      if (signal.aborted) return;
      this.error = e;
      this.status = 'failed';
    }
  }

  set(value: T): void {
    this.data = value;
    this.status = 'ready';
  }

  dispose(): void {
    this.#ctrl.abort();
  }
}
