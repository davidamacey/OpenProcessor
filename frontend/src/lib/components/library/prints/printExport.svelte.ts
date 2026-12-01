/**
 * The newest export of the document the editor shows: started on a press, followed while the
 * server is writing the file, and read again when the page opens on a document whose export is
 * still running. The words, sizes and the file link are the server's; this only remembers them.
 */
import type { PrintOutput } from '$contracts/ts/libraryWire';
import { apiErrorText } from '$lib/api_errors';
import { exportPrint, getPrintOutput } from '$lib/api_libraryPrints';
import { pollWhile } from '$lib/jobs/followJob';

const ACTIVE = ['queued', 'running'];

/** What the server reports once it knows the document an output was made from. */
export type StampedOutput = PrintOutput & { layout_revision?: number };

export class PrintExport {
  output = $state.raw<StampedOutput | null>(null);
  /** The server's sentence for a start or a read that did not go through. */
  error = $state<string | null>(null);
  starting = $state(false);

  readonly active = $derived(
    this.starting || (this.output !== null && ACTIVE.includes(this.output.status)),
  );

  #printId: string;
  #ctrl = new AbortController();

  constructor(printId: string, initial: PrintOutput | null) {
    this.#printId = printId;
    this.output = initial;
    if (initial && ACTIVE.includes(initial.status)) void this.#follow();
  }

  close(): void {
    this.#ctrl.abort();
  }

  async start(): Promise<void> {
    if (this.active) return;
    this.starting = true;
    this.error = null;
    try {
      await exportPrint(this.#printId);
    } catch (e) {
      this.error = apiErrorText(e);
      return;
    } finally {
      this.starting = false;
    }
    await this.#follow();
  }

  async #follow(): Promise<void> {
    const signal = this.#ctrl.signal;
    try {
      await pollWhile(
        (s) => getPrintOutput(this.#printId, s),
        (o) => ACTIVE.includes(o.status),
        {
          signal,
          onUpdate: (o) => {
            if (!signal.aborted) this.output = o;
          },
        },
      );
    } catch (e) {
      if (!signal.aborted) this.error = apiErrorText(e);
    }
  }
}
