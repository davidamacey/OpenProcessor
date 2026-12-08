/**
 * The document the editor shows: read from the server, followed while its pages are still being
 * laid out, with the page and slot the person is on. What a page holds, its geometry, its
 * resolution levels and its warnings are the server's; this only remembers where the person is.
 */
import type {
  PageEdit,
  PrintDocument,
  PrintEdit,
  PrintPage,
  PrintSlot,
  SlotEdit,
} from '$contracts/ts/libraryWire';
import { ApiError, apiErrorText } from '$lib/api_errors';
import { getPrint, putPrint } from '$lib/api_libraryPrints';
import { pollWhile } from '$lib/jobs/followJob';
import { spreadsOf } from './pageGeometry';

export type DocumentStatus = 'loading' | 'ready' | 'failed';

/** What an edit came to: taken, refused in the server's words, behind the server's revision, or
 *  not sent because another edit is still on its way. */
export type EditResult =
  | { kind: 'ok' }
  | { kind: 'refused'; message: string }
  | { kind: 'conflict'; message: string }
  | { kind: 'busy' };

const CHANGED_ELSEWHERE =
  'This document was changed elsewhere. Reload to see the latest version.';

/** The edit of one page that changes only what `over` names. */
export function pageEdit(pageId: string | null, over: Partial<PageEdit>): PageEdit {
  return {
    page_id: pageId,
    template_id: null,
    after_page_id: null,
    remove: false,
    slots: [],
    texts: [],
    ...over,
  };
}

export class PrintDocumentState {
  status = $state<DocumentStatus>('loading');
  error = $state<unknown>(null);
  doc = $state.raw<PrintDocument | null>(null);
  pageId = $state<string | null>(null);
  slotId = $state<string | null>(null);
  /** An edit is on its way; a second one waits for the person to press again. */
  busy = $state(false);
  /** The server's sentence for the last edit that did not go through; null when none stands. */
  editError = $state<string | null>(null);
  /** The last edit was behind the server's revision: the screen shows an older document. */
  conflict = $state(false);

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

  /** Sends one edit against the revision on screen and takes the document the server answers.
   *  `inline` keeps a refusal out of the page's own message: the dialog that made the edit shows
   *  it. */
  async edit(
    change: Pick<PrintEdit, 'pages'> & Partial<Pick<PrintEdit, 'title' | 'page_order'>>,
    opts: { inline?: boolean } = {},
  ): Promise<EditResult> {
    const doc = this.doc;
    if (!doc) return { kind: 'refused', message: CHANGED_ELSEWHERE };
    if (this.busy) return { kind: 'busy' };
    this.busy = true;
    this.editError = null;
    try {
      const next = await putPrint(doc.print_id, {
        expected_revision: doc.revision,
        title: null,
        page_order: null,
        ...change,
      });
      this.conflict = false;
      this.#take(next);
      return { kind: 'ok' };
    } catch (e) {
      if (e instanceof ApiError && e.status === 409) {
        const message = e.detail ?? CHANGED_ELSEWHERE;
        this.conflict = true;
        this.editError = message;
        return { kind: 'conflict', message };
      }
      const message = apiErrorText(e);
      if (!opts.inline) this.editError = message;
      return { kind: 'refused', message };
    } finally {
      this.busy = false;
    }
  }

  editSlot(
    pageId: string,
    slot: SlotEdit,
    opts: { inline?: boolean } = {},
  ): Promise<EditResult> {
    return this.edit({ pages: [pageEdit(pageId, { slots: [slot] })] }, opts);
  }

  setTemplate(
    pageId: string,
    templateId: string,
    opts: { inline?: boolean } = {},
  ): Promise<EditResult> {
    return this.edit({ pages: [pageEdit(pageId, { template_id: templateId })] }, opts);
  }

  /** Adds a page of `templateId` after `afterPageId` and goes to it. */
  async addPage(
    templateId: string,
    afterPageId: string | null,
    opts: { inline?: boolean } = {},
  ): Promise<EditResult> {
    const before = this.pages.map((p) => p.page_id);
    const result = await this.edit(
      {
        pages: [pageEdit(null, { template_id: templateId, after_page_id: afterPageId })],
      },
      opts,
    );
    const added = this.pages.find((p) => !before.includes(p.page_id));
    if (result.kind === 'ok' && added) this.selectPage(added.page_id);
    return result;
  }

  /** Removes a page and goes to the page that took its place. */
  async removePage(pageId: string): Promise<EditResult> {
    const at = this.pages.findIndex((p) => p.page_id === pageId);
    const result = await this.edit({ pages: [pageEdit(pageId, { remove: true })] });
    if (result.kind === 'ok') {
      const next = this.pages[Math.min(at, this.pages.length - 1)];
      if (next) this.selectPage(next.page_id);
    }
    return result;
  }

  /** Moves a page `delta` places by sending the whole new order. */
  movePage(pageId: string, delta: number): Promise<EditResult> {
    const order = this.pages.map((p) => p.page_id);
    const from = order.indexOf(pageId);
    const to = from + delta;
    if (from < 0 || to < 0 || to >= order.length) {
      return Promise.resolve({
        kind: 'refused',
        message: 'That page cannot move further.',
      });
    }
    order.splice(to, 0, order.splice(from, 1)[0]!);
    return this.reorder(order);
  }

  /** Sends the pages in a new order, every page id once. */
  reorder(order: string[]): Promise<EditResult> {
    return this.edit({ pages: [], page_order: order });
  }

  setText(
    pageId: string,
    textId: string,
    text: string,
    opts: { inline?: boolean } = {},
  ): Promise<EditResult> {
    return this.edit(
      { pages: [pageEdit(pageId, { texts: [{ text_id: textId, text }] })] },
      opts,
    );
  }

  dismissError(): void {
    this.editError = null;
  }

  /** Reads the document again after a conflict, keeping the person's place when it is still there. */
  async reload(): Promise<void> {
    const doc = this.doc;
    if (!doc) return;
    try {
      this.#take(await getPrint(doc.print_id, this.#ctrl.signal));
      this.conflict = false;
      this.editError = null;
    } catch (e) {
      if (!this.#ctrl.signal.aborted) this.editError = apiErrorText(e);
    }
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
