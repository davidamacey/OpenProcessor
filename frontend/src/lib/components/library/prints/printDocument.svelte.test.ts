import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { PrintDocument, PrintPage } from '$contracts/ts/libraryWire';
import { PrintDocumentState } from './printDocument.svelte';

const api = { getPrint: vi.fn() };
vi.mock('$lib/api_libraryPrints', () => ({
  getPrint: (...a: unknown[]) => api.getPrint(...a),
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

beforeEach(() => api.getPrint.mockReset());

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
