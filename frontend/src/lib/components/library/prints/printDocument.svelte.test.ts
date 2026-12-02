import { beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api_errors';
import type { PrintDocument, PrintPage } from '$contracts/ts/libraryWire';
import { PrintDocumentState } from './printDocument.svelte';

const api = { getPrint: vi.fn(), putPrint: vi.fn() };
vi.mock('$lib/api_libraryPrints', () => ({
  getPrint: (...a: unknown[]) => api.getPrint(...a),
  putPrint: (...a: unknown[]) => api.putPrint(...a),
}));
vi.mock('$lib/jobs/followJob', () => ({
  pollWhile: async (
    read: (s?: AbortSignal) => Promise<unknown>,
    isActive: (v: unknown) => boolean,
    opts: { onUpdate?: (v: unknown) => void } = {},
  ) => {
    for (;;) {
      const value = await read();
      opts.onUpdate?.(value);
      if (!isActive(value)) return value;
    }
  },
}));

const page = (id: string, side: string, slots: string[] = ['s1']): PrintPage =>
  ({
    page_id: id,
    side,
    slots: slots.map((s) => ({ slot_id: s })),
    texts: [],
    shapes: [],
  }) as unknown as PrintPage;
const doc = (state: string, pages: PrintPage[] = []): PrintDocument =>
  ({
    print_id: 'p1',
    state,
    revision: 3,
    pages,
    warnings: [],
  }) as unknown as PrintDocument;
const book = [
  page('cover', 'single'),
  page('a', 'left', ['s1', 's2']),
  page('b', 'right'),
];

beforeEach(() => {
  api.getPrint.mockReset();
  api.putPrint.mockReset();
});

describe('the document being edited', () => {
  it("reads the document, selects its first page and that page's first slot", async () => {
    api.getPrint.mockResolvedValue(doc('draft', book));
    const s = new PrintDocumentState();
    await s.open('p1');
    expect(s.status).toBe('ready');
    expect(api.getPrint.mock.calls[0]![0]).toBe('p1');
    expect(s.page?.page_id).toBe('cover');
    expect(s.slot?.slot_id).toBe('s1');
  });

  it('moves between pages and lands on the first slot of each, stopping at both ends', async () => {
    api.getPrint.mockResolvedValue(doc('draft', book));
    const s = new PrintDocumentState();
    await s.open('p1');
    expect(s.canStep(-1)).toBe(false);
    s.step(1);
    expect(s.page?.page_id).toBe('a');
    s.selectSlot('s2');
    expect(s.slot?.slot_id).toBe('s2');
    s.selectPage('b');
    expect(s.slot?.slot_id).toBe('s1');
    expect(s.canStep(1)).toBe(false);
    s.step(1);
    expect(s.page?.page_id).toBe('b');
    expect(s.spread.map((p) => p.page_id)).toEqual(['a', 'b']);
  });

  it('follows a document that is still being laid out and settles on the finished one', async () => {
    api.getPrint
      .mockResolvedValueOnce(doc('laying_out'))
      .mockResolvedValueOnce(doc('draft', book));
    const s = new PrintDocumentState();
    const opened = s.open('p1');
    await opened;
    expect(api.getPrint).toHaveBeenCalledTimes(2);
    expect(s.doc?.state).toBe('draft');
    expect(s.page?.page_id).toBe('cover');
  });

  it('fails as a whole when the document cannot be read, and a second open starts clean', async () => {
    api.getPrint
      .mockRejectedValueOnce(new Error('gone'))
      .mockResolvedValueOnce(doc('draft', book));
    const s = new PrintDocumentState();
    await s.open('p1');
    expect(s.status).toBe('failed');
    expect(s.doc).toBeNull();
    await s.open('p2');
    expect(s.status).toBe('ready');
  });
});

describe('editing the document', () => {
  async function opened() {
    api.getPrint.mockResolvedValue(doc('draft', book));
    const s = new PrintDocumentState();
    await s.open('p1');
    return s;
  }
  const afterEdit = (revision: number, pages = book) =>
    ({ ...doc('draft', pages), revision }) as PrintDocument;

  it('sends the revision on screen and takes the answer, keeping the page the person is on', async () => {
    const s = await opened();
    s.selectPage('a');
    api.putPrint.mockResolvedValue(afterEdit(4));
    const result = await s.editSlot('a', {
      slot_id: 's2',
      image_id: 'img9',
      crop: null,
      locked: null,
      reset: false,
    });
    expect(result).toEqual({ kind: 'ok' });
    expect(api.putPrint).toHaveBeenCalledExactlyOnceWith('p1', {
      expected_revision: 3,
      title: null,
      page_order: null,
      pages: [
        {
          page_id: 'a',
          template_id: null,
          after_page_id: null,
          remove: false,
          slots: [
            { slot_id: 's2', image_id: 'img9', crop: null, locked: null, reset: false },
          ],
          texts: [],
        },
      ],
    });
    expect(s.doc?.revision).toBe(4);
    expect(s.page?.page_id).toBe('a');
    expect(s.busy).toBe(false);
  });

  it('says the document changed elsewhere on a 409, keeps what is on screen, and reloads on request', async () => {
    const s = await opened();
    api.putPrint.mockRejectedValue(
      new ApiError(409, '/prints/p1', {
        detail: {
          error: 'print_revision_conflict',
          message: 'Someone changed this document.',
        },
      }),
    );
    const result = await s.editSlot('a', {
      slot_id: 's1',
      image_id: null,
      crop: null,
      locked: null,
      reset: true,
    });
    expect(result).toEqual({
      kind: 'conflict',
      message: 'Someone changed this document.',
    });
    expect(s.conflict).toBe(true);
    expect(s.editError).toBe('Someone changed this document.');
    expect(s.doc?.revision).toBe(3);
    api.getPrint.mockResolvedValue(afterEdit(7));
    await s.reload();
    expect(s.conflict).toBe(false);
    expect(s.editError).toBeNull();
    expect(s.doc?.revision).toBe(7);
  });

  it('words a 409 that carries no sentence as a document changed elsewhere', async () => {
    const s = await opened();
    api.putPrint.mockRejectedValue(new ApiError(409, '/prints/p1', null));
    const result = await s.editSlot('a', {
      slot_id: 's1',
      image_id: null,
      crop: null,
      locked: null,
      reset: true,
    });
    expect(result).toMatchObject({ kind: 'conflict' });
    expect(s.editError).toBe(
      'This document was changed elsewhere. Reload to see the latest version.',
    );
  });

  it("shows a refusal in the server's words, and in a dialog only when asked to stay out of the page", async () => {
    const s = await opened();
    const refusal = new ApiError(422, '/prints/p1', {
      detail: { error: 'print_cut_face', message: 'That crop would cut a face.' },
    });
    api.putPrint.mockRejectedValue(refusal);
    const crop = {
      slot_id: 's1',
      image_id: null,
      crop: [0, 0, 0.5, 0.5],
      locked: null,
      reset: false,
    };
    expect(await s.editSlot('a', crop)).toEqual({
      kind: 'refused',
      message: 'That crop would cut a face.',
    });
    expect(s.editError).toBe('That crop would cut a face.');
    s.dismissError();
    expect(s.editError).toBeNull();
    expect(await s.editSlot('a', crop, { inline: true })).toEqual({
      kind: 'refused',
      message: 'That crop would cut a face.',
    });
    expect(s.editError).toBeNull();
  });

  it('does not send a second edit while one is on its way', async () => {
    const s = await opened();
    let release: (d: PrintDocument) => void = () => {};
    api.putPrint.mockReturnValue(new Promise<PrintDocument>((r) => (release = r)));
    const first = s.editSlot('a', {
      slot_id: 's1',
      image_id: null,
      crop: null,
      locked: null,
      reset: true,
    });
    expect(s.busy).toBe(true);
    expect(
      await s.editSlot('a', {
        slot_id: 's2',
        image_id: null,
        crop: null,
        locked: null,
        reset: true,
      }),
    ).toEqual({ kind: 'busy' });
    release(afterEdit(4));
    await first;
    expect(api.putPrint).toHaveBeenCalledTimes(1);
  });
});

describe('editing pages', () => {
  const taken = (pages: PrintPage[], revision = 4) =>
    ({ ...doc('draft', pages), revision }) as PrintDocument;
  async function opened() {
    api.getPrint.mockResolvedValue(doc('draft', book));
    const s = new PrintDocumentState();
    await s.open('p1');
    return s;
  }
  const sent = () => api.putPrint.mock.calls.at(-1)![1];

  it('changes the template of a page', async () => {
    const s = await opened();
    api.putPrint.mockResolvedValue(taken(book));
    await s.setTemplate('a', 'book_2_stacked');
    expect(sent().pages).toEqual([
      {
        page_id: 'a',
        template_id: 'book_2_stacked',
        after_page_id: null,
        remove: false,
        slots: [],
        texts: [],
      },
    ]);
  });

  it('adds a page after the one on screen and lands on the new page', async () => {
    const s = await opened();
    api.putPrint.mockResolvedValue(
      taken([book[0]!, book[1]!, page('new', 'right'), book[2]!]),
    );
    await s.addPage('book_1_full', 'a');
    expect(sent().pages).toEqual([
      {
        page_id: null,
        template_id: 'book_1_full',
        after_page_id: 'a',
        remove: false,
        slots: [],
        texts: [],
      },
    ]);
    expect(s.page?.page_id).toBe('new');
  });

  it('removes a page and lands on the page that took its place', async () => {
    const s = await opened();
    s.selectPage('a');
    api.putPrint.mockResolvedValue(taken([book[0]!, book[2]!]));
    await s.removePage('a');
    expect(sent().pages).toEqual([
      {
        page_id: 'a',
        template_id: null,
        after_page_id: null,
        remove: true,
        slots: [],
        texts: [],
      },
    ]);
    expect(s.page?.page_id).toBe('b');
  });

  it('moves a page one place by sending the whole new order, and does nothing at either end', async () => {
    const s = await opened();
    api.putPrint.mockResolvedValue(taken([book[0]!, book[2]!, book[1]!]));
    await s.movePage('a', 1);
    expect(sent().page_order).toEqual(['cover', 'b', 'a']);
    expect(sent().pages).toEqual([]);
    api.putPrint.mockClear();
    expect(await s.movePage('cover', -1)).toEqual({
      kind: 'refused',
      message: 'That page cannot move further.',
    });
    expect(api.putPrint).not.toHaveBeenCalled();
  });

  it('sends a new order from a drag as it is', async () => {
    const s = await opened();
    api.putPrint.mockResolvedValue(taken(book));
    await s.reorder(['b', 'cover', 'a']);
    expect(sent().page_order).toEqual(['b', 'cover', 'a']);
  });

  it("sends an edited text, kept out of the page's own message when a dialog or form shows it", async () => {
    const s = await opened();
    api.putPrint.mockRejectedValue(
      new ApiError(422, '/prints/p1', {
        detail: { error: 'print_text_too_long', message: 'That caption is too long.' },
      }),
    );
    const result = await s.setText('a', 't1', 'Alfama at dusk', { inline: true });
    expect(result).toEqual({ kind: 'refused', message: 'That caption is too long.' });
    expect(sent().pages[0].texts).toEqual([{ text_id: 't1', text: 'Alfama at dusk' }]);
    expect(s.editError).toBeNull();
  });
});
