/**
 * The document the editor shows: read from the server, followed while its pages are still being
 * laid out, with the page and slot the person is on. What a page holds, its geometry, its
 * resolution levels and its warnings are the server's; this only remembers where the person is.
 */
import type { PrintDocument, PrintPage, PrintSlot } from '$contracts/ts/libraryWire';
import { getPrint } from '$lib/api_libraryPrints';
import { pollWhile } from '$lib/jobs/followJob';
import { spreadsOf } from './pageGeometry';

export type DocumentStatus = 'loading' | 'ready' | 'failed';

export class PrintDocumentState {
  status = $state<DocumentStatus>('loading');
  error = $state<unknown>(null);
  doc = $state.raw<PrintDocument | null>(null);
  pageId = $state<string | null>(null);
  slotId = $state<string | null>(null);

  readonly pages = $derived<PrintPage[]>(this.doc?.pages ?? []);
  readonly index = $derived(this.pages.findIndex((p) => p.page_id === this.pageId));
  readonly page = $derived<PrintPage | null>(this.pages[this.index] ?? null);
  readonly slot = $derived<PrintSlot | null>(
    this.page?.slots.find((s) => s.slot_id === this.slotId) ??
      this.page?.slots[0] ??
      null,
  );
  readonly spread = $derived<PrintPage[]>(
    spreadsOf(this.pages).find((s) => s.some((p) => p.page_id === this.pageId)) ?? [],
  );

  #ctrl = new AbortController();

  async open(printId: string): Promise<void> {
    this.#ctrl.abort();
    const mine = (this.#ctrl = new AbortController());
    this.status = 'loading';
    this.error = null;
    this.doc = null;
    this.pageId = null;
    this.slotId = null;
    try {
      await pollWhile(
        (signal) => getPrint(printId, signal),
        (d) => d.state === 'laying_out',
        {
          signal: mine.signal,
          onUpdate: (d) => {
            if (mine.signal.aborted) return;
            this.#take(d);
            this.status = 'ready';
          },
        },
      );
    } catch (e) {
      if (mine.signal.aborted) return;
      this.error = e;
      this.status = 'failed';
    }
  }

  close(): void {
    this.#ctrl.abort();
  }

  selectPage(pageId: string): void {
    if (this.pages.some((p) => p.page_id === pageId)) {
      this.pageId = pageId;
      this.slotId = null;
    }
  }

  selectSlot(slotId: string): void {
    this.slotId = slotId;
  }

  canStep(delta: number): boolean {
    const to = this.index + delta;
    return this.index >= 0 && to >= 0 && to < this.pages.length;
  }

  step(delta: number): void {
    if (this.canStep(delta)) this.selectPage(this.pages[this.index + delta]!.page_id);
  }

  /** Takes a document as the server sent it, keeping the person's place when it is still there. */
  #take(doc: PrintDocument): void {
    this.doc = doc;
    if (!doc.pages.some((p) => p.page_id === this.pageId)) {
      this.pageId = doc.pages[0]?.page_id ?? null;
      this.slotId = null;
    }
  }
}
